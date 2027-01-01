"""Small fixed-work screen. Reuse eight single-stream results as the baseline
for synchronized waves, then time one fresh document per prefill size.
"""
import hashlib
import json
import statistics
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import longdoc, run, stats, workload
from .longctx import parse_sizes

STREAM_FIELDS = ("stalls_over_150ms", "max_gap_ms", "p95_gap_ms", "median_step_ms", "tok_per_step")

def check_decode(r):
    """Report invalid observations explicitly. Keep them in the denominator."""
    if r.get("ok"):
        r["reasoning_only"] = bool(r["reasoning_chars"] and not r["content_chars"] and not r["tool_calls"])
        if r.get("tool_calls") or r["n_chunks"] < 6 or (r["decode_s"] or 0) < 0.001:
            r["valid_decode"] = False
            r["decode_note"] = "tool output, fewer than six text events or less than 1 ms"
    return r


def configure(a):
    if a.mode not in run.WAVE_MODES:
        if a.levels is not None or a.contexts is not None:
            raise SystemExit("--levels and --contexts require --mode balanced or release-gate")
        return
    gate = a.mode == "release-gate"
    if a.conc != 1 or a.categories or a.prompts:
        raise SystemExit("%s uses bundled prompts and a c1 baseline. Use --levels for waves" % a.mode)
    if not a.prime:
        raise SystemExit("%s primes c1 for wave comparison. Omit --no-prime" % a.mode)
    if a.max_tokens <= run.MIN_DECODE_TOKENS:
        raise SystemExit("%s needs --max-tokens above %d" % (a.mode, run.MIN_DECODE_TOKENS))
    default_levels = "4,8,16" if gate else "4,8"
    default_sizes = "8k,32k,128k" if gate else "8k,32k"
    try:
        levels = [int(x) for x in (a.levels if a.levels is not None else default_levels).split(",")]
        sizes = parse_sizes(a.contexts if a.contexts is not None else default_sizes)
    except (ValueError, OverflowError):
        raise SystemExit("expected --levels 4,8 and --contexts 8k,32k") from None
    if gate and 1 in levels:
        levels.remove(1)  # --levels 1 runs the single-stream baseline alone.
    if not set(levels) <= {2, 4, 8, 16, 32, 64} or len(set(levels)) != len(levels):
        raise SystemExit("choose distinct --levels from 2,4,8,16,32,64 (c1 is already included)")
    if not sizes or min(sizes) < 256:
        raise SystemExit("--contexts needs at least one size of 256 tokens or more")
    a.levels, a.contexts = levels, sorted(set(sizes))


def model_limit(arm):
    models = arm.meta.get("models")
    if not isinstance(models, dict):
        return None
    for model in models.get("data") or []:
        if model.get("id") == arm.model:
            try:
                return int(model.get("max_model_len") or 0) or None
            except (TypeError, ValueError):
                return None


def wave_jobs(pool, first, c):
    """The first eight are the same primed C1 jobs at every concurrency."""
    seed = next(iter(first.values()))[0]["seed"]
    return [first[p["id"]][0] if p["id"] in first else {"prompt": p, "variant": 0, "seed": seed}
            for p in pool[:max(8, c)]]


def wave(arm, jobs, a, prime=False):
    """Launch together. Count the whole response through the last usage,
    excluding thread creation and teardown. Keep individual timings for audit.
    """
    gate = threading.Barrier(len(jobs))

    def send(job):
        try:
            gate.wait(timeout=30)
            if prime:
                r = run.one(arm, job["prompt"], a, 1, job["seed"])
            else:
                r = run.measure_prompt(arm, job["prompt"], a, job["seed"])
        except Exception as exc:
            r = {"ok": False, "error": "wave worker failed: %r" % exc}
        r.update(id=job["prompt"]["id"], key=run.key_of(job))
        if not a.keep_text:
            r.pop("text", None)
        if not a.keep_chunks:
            r.pop("chunks", None)
        return r

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        recs = list(pool.map(send, jobs))
    start = min((r["t_send"] for r in recs if r["ok"]), default=0)
    for r in recs:
        if r["ok"]:
            r["t_start_s"] = r.pop("t_send") - start
    return recs


def peak_overlap(intervals):
    return max((sum(lo <= t < hi for lo, hi in intervals) for t, _ in intervals), default=0)


def level(waves):
    """Each wave costs the time from first send to last finish, including TTFT.
    Count concurrent text streams at the client. GPU batch size is unknown.
    """
    recs = [r for batch in waves for r in batch]
    ok = [r for r in recs if r["ok"]]
    valid = [r for r in ok if r.get("valid_decode")]
    times = [r["ttft_s"] * 1000 for r in ok if r.get("ttft_s") is not None]
    row = {"conc": len(waves[0]), "requests": len(recs), "failed": len(recs) - len(ok),
           "valid_decode": len(valid), "completion_tokens": sum(r["completion_tokens"] for r in ok),
           "median_stream_tok_s": round(statistics.median(r["tok_s"] for r in valid), 2) if valid else None,
           "median_ttft_ms": round(statistics.median(times), 1) if times else None,
           "p90_ttft_ms": round(stats.quantile(times, 0.9), 1) if times else None}
    row.update(run.stream_summary(ok))
    if any("copy_match" in r for r in ok):
        row["transitions"] = sum(r.get("transition", False) for r in ok)
        row["copies"] = sum(r.get("copy_match", False) for r in ok)
    row["reasoning_only"] = sum(bool(r.get("reasoning_only")) for r in ok)
    row["early_stop"] = sum(r.get("finish_reason") == "stop" for r in ok)
    row["failed_primes"] = sum("prime" in r and not r["prime"]["ok"] for r in recs)
    if row["failed"] or row["failed_primes"]:
        return row
    wall = decode_wall = 0
    peaks, in_flight, launch_ms = [], [], []
    for batch in waves:
        requests = [(r.get("t_start_s", 0), r.get("t_start_s", 0) + r["total_s"]) for r in batch]
        wall += max(end for _, end in requests)
        launch_ms.append(round(1000 * max(start for start, _ in requests), 2))
        in_flight.append(peak_overlap(requests))
        intervals = []
        for r in batch:
            if r.get("decode_s"):
                t = r.get("t_start_s", 0) + r["ttft_s"]
                intervals.append((t, t + r["decode_s"]))
        if intervals:
            decode_wall += max(hi for _, hi in intervals) - min(lo for lo, _ in intervals)
        peaks.append(peak_overlap(intervals))
    if decode_wall > 0:
        row["mean_decoding"] = round(sum(r.get("decode_s") or 0 for r in ok) / decode_wall, 2)
    if len(valid) == len(recs) and decode_wall > 0:
        row["decode_tok_s"] = round(sum(r["decode_tokens"] for r in valid) / decode_wall, 2)
    row.update(wall_s=round(wall, 5), block_tok_s=round(row["completion_tokens"] / wall, 2),
               peak_decoding_by_wave=peaks, peak_in_flight_by_wave=in_flight, launch_ms_by_wave=launch_ms)
    return row


def prefill(arm, a, n, cpt, sources):
    limit = model_limit(arm)
    row = {"context": n, "ok": False}
    if limit and n + 4 > limit:
        return dict(row, skipped=True, error="over model limit %d" % limit)
    salt = uuid.uuid4().hex
    gate = getattr(a, "mode", None) == "release-gate"
    kind = "generated" if gate else "prose" if n <= 8192 else "mixed"
    source = None if gate else sources[kind]
    question = "Summarize the main topics and explain three important decisions in this document."
    doc, counted, converged = longdoc.sized(
        arm.url, arm.model, n, cpt, salt=salt, question=question, headers=arm.headers, tries=4,
        source=None if gate else lambda size, tag: workload.document(source, size, tag))
    row.update(salt=salt, tokenized=counted, sizing_converged=converged, corpus=kind,
               corpus_sha256=hashlib.sha256((doc.partition("\n")[2] if gate else source).encode()).hexdigest())
    if not gate and len(doc) >= len(source) and (counted is None or counted < n * 0.98):
        return dict(row, skipped=True, error="above frozen corpus size, use longctx")
    if limit and counted and counted + 4 > limit:
        return dict(row, skipped=True, error="over model limit %d" % limit)
    prompt = {"messages": longdoc.messages(doc, question)}
    fields = ("ttft_s", "prompt_tokens", "cached_tokens", "completion_tokens", "error", "spec") + STREAM_FIELDS
    r = run.one(arm, prompt, a, 4, metrics=a.metrics)
    for k in fields:
        if k in r:
            row[k] = r[k]
    if not r["ok"]:
        return row
    if gate:
        warm = run.one(arm, prompt, a, 4, metrics=a.metrics)
        row["warm"] = {k: warm[k] for k in ("ok",) + fields if k in warm}
    n_input, cached, ttft = r.get("prompt_tokens"), r.get("cached_tokens") or 0, r.get("ttft_s")
    if (not isinstance(n_input, int) or not isinstance(cached, int) or not 0 <= cached < n_input
            or not ttft or ttft <= 0):
        return dict(row, error="missing or invalid prompt usage / first token")
    if cached > n_input * 0.02:
        return dict(row, error="over 2% cached, fresh rate withheld")
    return dict(row, ok=True, cache_unknown=r.get("cached_tokens") is None,
                prefill_tok_s=round((n_input - cached) / ttft, 1))


def tool_probe(arm, a, p, seed):
    """Observe the streamed tool call. Never execute it."""
    cap = min(a.max_tokens, p.get("max_tokens", a.max_tokens))
    r = run.one(arm, p, a, cap, seed)
    fields = ("ok", "error", "ttft_s", "total_s", "completion_tokens", "finish_reason", "n_chunks", "tool_calls", "sha256")
    out = {k: r[k] for k in fields + STREAM_FIELDS if k in r}
    if "thinking" in p:
        out.update(max_tokens=cap, thinking=p["thinking"])
    calls = (r.get("text") or {}).get("tool_calls") or []
    names = {t["function"]["name"] for t in p["tools"]}
    try:
        parsed = bool(calls) and all(t["name"] in names and isinstance(json.loads(t["arguments"]), dict)
                                     for t in calls)
    except (ValueError, KeyError, TypeError):
        parsed = False
    return dict(out, id=p["id"], parsed=parsed)


def measure(arm, a, body, jobs, results, cpt):
    start = time.perf_counter()
    # With repeats, variants or sampling, replay only the first job per prompt.
    first = {}
    for j, r in zip(jobs, results):
        first.setdefault(j["prompt"]["id"], (j, r))
    refs = [first[p["id"]][1] for p in body["pool"][:8]]
    baseline = level([[r] for r in refs])
    levels = [baseline]
    for c in a.levels:
        planned = wave_jobs(body["pool"], first, c)
        if not a.quiet:
            print("%s: %d × %d streams" % (arm.label, len(planned) // c, c), file=sys.stderr, flush=True)
        waves = []
        for i in range(0, len(planned), c):
            batch = planned[i:i+c]
            primes = wave(arm, batch, a, prime=True)
            measured = wave(arm, batch, a)
            for r, pr in zip(measured, primes):
                r["prime"] = {k: pr.get(k) for k in ("ok", "ttft_s", "prompt_tokens", "cached_tokens", "error")}
            waves.append(measured)
        row = level(waves)
        row["waves"] = waves
        if row.get("block_tok_s") and baseline.get("block_tok_s"):
            if len(planned) == len(refs):
                row["speedup_vs_c1"] = round(row["block_tok_s"] / baseline["block_tok_s"], 3)
            by_key = {r["key"]: r for batch in waves for r in batch}
            row["matched_vs_c1"] = len(refs)
            row["identical_vs_c1"] = sum(by_key[ref["key"]]["sha256"] == ref["sha256"] for ref in refs)
        levels.append(row)
    contexts = []
    sources = workload.sources() if a.mode == "balanced" else None
    for n in a.contexts:
        if not a.quiet:
            print("%s: prefill ~%d tokens" % (arm.label, n), file=sys.stderr, flush=True)
        contexts.append(prefill(arm, a, n, cpt, sources))
    tools = [] if a.skip_tools else [tool_probe(arm, a, p, jobs[0]["seed"]) for p in body["tools"]]
    measured = [r for r in results if r["kind"] == "measure"]
    ok = [r for r in measured if r["ok"]]
    c1 = {"requests": len(measured), "failed": len(measured) - len(ok),
          "reasoning_only": sum(bool(r.get("reasoning_only")) for r in ok),
          "early_stop": sum(r["finish_reason"] == "stop" for r in ok),
          "valid": sum(r["valid_decode"] for r in ok),
          "failed_primes": sum(not r["prime"]["ok"] for r in measured)}
    if ok and len(ok) == len(measured) and not c1["failed_primes"]:
        c1["e2e_tok_s"] = round(sum(r["completion_tokens"] for r in ok) / sum(r["total_s"] for r in ok), 2)
    return {"c1": c1, "tools": tools, "baseline_keys": [r["key"] for r in refs], "levels": levels, "prefill": contexts,
            "elapsed_s": round(time.perf_counter() - start, 2)}
