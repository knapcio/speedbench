"""Descriptive release thresholds, independent of paired statistical verdicts."""
import math
import statistics

from . import run


def metrics(doc):
    values = {}

    def add(group, row, fields):
        for key in fields:
            value = row.get(key)
            if value is not None and math.isfinite(value):
                values[group + " " + key] = value

    stream = ("median_ttft_ms", "stalls_over_150ms", "max_gap_ms", "median_step_ms", "tok_per_step")
    summary = doc["summary"]
    for group, row in summary.items():
        if isinstance(row, dict):
            add(group, row, ("geomean_tok_s", "median_tok_s", "aggregate_tok_s", "median_prime_ttft_ms",
                             "median_ttft_ms", "stalls_over_150ms", "max_gap_ms"))
    # Include short answers in latency and stall counts. Split structured tasks by thinking mode.
    for group, row in run.stream_groups(doc["requests"]):
        add(group, row, stream + ("median_tok_s",))
    add("ALL", summary, ("aggregate_throughput_tok_s",))
    screen = doc.get("balanced") or {}
    add("c1", screen.get("c1", {}), ("e2e_tok_s",))
    for lv in screen.get("levels", []):
        add("c%d" % lv["conc"], lv, stream + ("block_tok_s", "decode_tok_s", "median_stream_tok_s", "p90_ttft_ms"))
    for row in screen.get("prefill", []):
        group = "prefill %d" % row["context"]
        add(group, row, ("prefill_tok_s", "ttft_s", "stalls_over_150ms"))
        add(group + " warm", row.get("warm") or {}, ("ttft_s", "stalls_over_150ms"))
    for tool in screen.get("tools", []):
        add(tool["id"], tool, ("ttft_s", "total_s", "stalls_over_150ms", "max_gap_ms"))
    return values


def arm_metrics(docs):
    runs = [metrics(d) for d in docs]
    return {k: statistics.median(r[k] for r in runs) for k in runs[0] if all(k in r for r in runs)}


def slower(key, base, candidate, threshold):
    """Rates fall, costs rise. A first stall exceeds any finite relative threshold."""
    if base is None or candidate is None:
        return False
    loss = base - candidate if key.endswith(("tok_s", "tok_per_step")) else candidate - base
    limit = base * threshold / 100
    return loss > limit and not math.isclose(loss, limit, rel_tol=1e-10)


def compare(arms, threshold, w):
    table = {label: arm_metrics(docs) for label, docs in arms.items()}
    keys = dict.fromkeys(k for values in table.values() for k in values)
    rows = []
    w("\nRelease checks (threshold %g%%, median across runs per arm)\n" % threshold)
    w("%-37s%s\n" % ("metric", "".join("%13s" % label for label in table)))
    for key in keys:
        values = {label: data.get(key) for label, data in table.items()}
        losses = [label for label, base in values.items() if label != "candidate"
                  and slower(key, base, values["candidate"], threshold)]
        rows.append({"metric": key, "values": values, "slower_than": losses})
        cells = "".join("%13.6g" % v if v is not None else "%13s" % "-" for v in values.values())
        w("%-37s%s%s\n" % (key, cells, "  SLOWER vs " + ", ".join(losses) if losses else ""))
    return {"threshold_pct": threshold, "rows": rows, "regressions": sum(bool(r["slower_than"]) for r in rows)}
