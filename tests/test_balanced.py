"""Fixed-work balanced screen, including the streaming HTTP path."""
import collections
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from speedbench import balanced, compare, prompts, registry, report, run, workload
from tests.test_e2e_mock import Mock


class Balanced(unittest.TestCase):
    def test_selection(self):
        body, _ = prompts.load()
        for skip in (False, True):
            ps = prompts.select(body, "balanced", skip)
            counts = collections.Counter(p["category"] for p in ps)
            self.assertEqual(len(counts), 6)
            self.assertEqual(set(counts.values()), {3})
            self.assertEqual(sum(p["category"] in workload.SHORT for p in ps), 12)
            self.assertTrue(all(not p.get("tools") for p in ps))

    def test_manifest(self):
        body, sha = prompts.load()
        self.assertEqual(sha, "07dc37be5a53d2681d462412fc5f94c69540e7c20233eee84df8f6b7118b73e2")
        data, digest = workload.load(body)
        self.assertEqual(digest, "b2d891024033ea3f9902a525d41855dcb1024245e4818bc993246005eb4b5df4")
        pool = data["pool"]
        self.assertEqual(len({p["messages"][0]["content"] for p in pool}), 64)
        self.assertEqual(len({p["id"] for p in pool}), 64)
        for i in range(0, 64, 4):
            self.assertEqual({p["category"] for p in pool[i:i+4]}, set(workload.SHORT))
        self.assertTrue(all(p in data["prompts"] for p in pool[:8]))
        self.assertTrue(all(p.get("tools") for p in data["tools"]))

    def test_prefill_corpora(self):
        sources = workload.sources()
        self.assertEqual({k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()}, {
            "prose": "593de279a4eb032969740ce5c2967144db85dbbd1ffb39fb168431d1106530f3",
            "mixed": "f46878d1564de492b6037015a4fb2d6227660aafc8e42f52bcd23bd404d868a4"})
        for text in sources.values():
            self.assertTrue(workload.document(text, 8192, "fresh").startswith("fresh"))

    def test_buffering(self):
        r = dict(ok=True, valid_decode=True, reasoning_chars=50, content_chars=0, tool_calls=0,
                 n_chunks=5, decode_s=0.25)
        self.assertFalse(balanced.check_decode(r)["valid_decode"])
        self.assertTrue(r["reasoning_only"])
        self.assertFalse(compare.decode_valid({"mode": "balanced", "temperature": 1})(r))
        self.assertFalse(balanced.check_decode(dict(r, valid_decode=True, n_chunks=20, decode_s=0.0001))["valid_decode"])

    def test_tool_probe(self):
        p = workload.build(prompts.load()[0])["tools"][0]
        a = type("Args", (), {"max_tokens": 96})()
        for arguments, expected in [('{"path":"sample"}', True), ('{"path":', False)]:
            reply = {"ok": True, "text": {"tool_calls": [{"name": "read_file", "arguments": arguments}]}}
            with patch.object(run, "one", return_value=reply):
                result = balanced.tool_probe(None, a, p, None)
                self.assertEqual(result["parsed"], expected)
                self.assertNotIn("text", result)

    def test_worker_failure(self):
        with patch.object(balanced.threading.Barrier, "wait", side_effect=balanced.threading.BrokenBarrierError):
            r, = balanced.wave(None, [{"prompt": {"id": "test"}, "seed": None}],
                               type("Args", (), {"keep_text": False, "keep_chunks": False})())
        self.assertFalse(r["ok"])

    def test_timing(self):
        r = dict(ok=True, valid_decode=True, completion_tokens=101, total_s=4,
                 decode_tokens=100, decode_s=2, ttft_s=1, tok_s=50)
        batches = [[r, dict(r, t_start_s=1)], [r, r]]
        row = balanced.level(batches)
        self.assertEqual(row["mean_decoding"], 1.6)
        self.assertEqual(row["wall_s"], 9)
        self.assertEqual(row["block_tok_s"], round(404/9, 2))
        self.assertEqual(row["decode_tok_s"], 400/5)
        self.assertEqual(row["median_stream_tok_s"], 50)
        self.assertEqual(row["peak_decoding_by_wave"], [2, 2])
        serial = balanced.level([[r, dict(r, ttft_s=3, total_s=6)]])
        self.assertEqual(serial["peak_decoding_by_wave"], [1])
        self.assertEqual(serial["peak_in_flight_by_wave"], [2])
        self.assertEqual(row["launch_ms_by_wave"], [1000, 0])
        failed = balanced.level([[r, dict(ok=False)]])
        self.assertEqual(failed["failed"], 1)
        self.assertNotIn("block_tok_s", failed)
        prime = balanced.level([[dict(r, prime={"ok": False})]])
        self.assertNotIn("block_tok_s", prime)
        short = balanced.level([[r, dict(r, valid_decode=False)]])
        self.assertNotIn("decode_tok_s", short)
        self.assertIn("block_tok_s", short)

    def test_prefill(self):
        arm = run.Arm("A", "http://localhost", "model")
        arm.meta = {"models": {"data": [{"id": "other", "max_model_len": 512},
                                        {"id": "model", "max_model_len": 16384}]}}
        a = type("Args", (), {"metrics": False})()
        sources = workload.sources()
        with patch.object(balanced.longdoc, "sized", return_value=("doc", None, False)), patch.object(run, "one") as one:
            self.assertTrue(balanced.prefill(arm, a, 32768, 3.6, sources)["skipped"])
            one.assert_not_called()
            for usage in ({"prompt_tokens": 8100, "cached_tokens": 100}, {"prompt_tokens": 8000}):
                one.return_value = dict(usage, ok=True, ttft_s=2)
                self.assertEqual(balanced.prefill(arm, a, 8192, 3.6, sources)["prefill_tok_s"], 4000)
            for resp in (dict(ok=True, ttft_s=2, prompt_tokens=8000, cached_tokens=7000),
                         dict(ok=True, ttft_s=2), dict(ok=True, ttft_s=None, prompt_tokens=8000),
                         dict(ok=False, error="timeout")):
                one.return_value = resp
                self.assertFalse(balanced.prefill(arm, a, 8192, 3.6, sources)["ok"])

    def test_cli_validation_before_requests(self):
        for args in (["--levels", "3"], ["--levels", "128"], ["--levels", "64,64"], ["--contexts", "-1"], ["--conc", "4"],
                     ["--max-tokens", "16"], ["--categories", "prose"]):
            with self.assertRaises(SystemExit), patch.object(run, "probe_metadata", side_effect=AssertionError):
                run.main(["--mode", "balanced", "--url", "http://localhost"] + args)

    def test_wide_waves(self):
        server = Mock("--step-ms", "2", "--prefill-ms-per-1k", "1", "--early-eos", "0")
        self.addCleanup(server.stop)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            path, = run.main(["--mode", "balanced", "--url", server.url, "--levels", "16,32,64",
                              "--max-tokens", "64", "--contexts", "1k", "--warmup-prefill", "0",
                              "--out", tmp + "/wide.json", "--no-chunks", "--quiet"])
            screen = json.loads(Path(path).read_text())["balanced"]
            self.assertEqual([r["conc"] for r in screen["levels"]], [1, 16, 32, 64])
            for row in screen["levels"][1:]:
                c = row["conc"]
                batch, = row["waves"]
                self.assertEqual(len(batch), c)
                self.assertEqual(len({r["key"] for r in batch}), c)
                self.assertEqual([r["key"] for r in batch[:8]], screen["baseline_keys"])
                self.assertNotIn("speedup_vs_c1", row)
                self.assertTrue(all(r["prime"]["ok"] for r in batch))
                self.assertEqual(row["matched_vs_c1"], 8)
                self.assertEqual(row["identical_vs_c1"], 8)
                self.assertEqual(row["valid_decode"], c)
                self.assertEqual(row["failed"], 0)
                self.assertGreater(row["peak_in_flight_by_wave"][0], 1)
                self.assertLessEqual(row["peak_decoding_by_wave"][0], row["peak_in_flight_by_wave"][0])
            self.assertIn("64/64", out.getvalue())
            self.assertIn("task set grows", out.getvalue())

    def test_streaming_and_compare(self):
        server = Mock("--step-ms", "1", "--prefill-ms-per-1k", "1", "--early-eos", "0",
                      "--reject-continuous", "--no-cache-report")
        self.addCleanup(server.stop)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            paths = run.main(["--mode", "balanced", "--arm", "A=" + server.url, "--arm", "B=" + server.url,
                              "--out", tmp + "/ab-", "--quiet", "--no-chunks", "--registry", tmp + "/reg"])
            doc = json.loads(Path(paths[0]).read_text())
            self.assertEqual(doc["settings"]["max_tokens"], 96)
            self.assertEqual(len(compare.measured(doc)), 18)
            self.assertEqual(len(doc["requests"]), 20)
            screen = doc["balanced"]
            self.assertEqual([r["corpus"] for r in screen["prefill"]], ["prose", "mixed"])
            self.assertEqual(len(screen["tools"]), 2)
            self.assertEqual([r["context"] for r in screen["prefill"]], [8192, 32768])
            self.assertTrue(all(r["prefill_tok_s"] > 0 and r["cached_tokens"] is None for r in screen["prefill"]))
            self.assertEqual(len({r["salt"] for r in screen["prefill"]}), 2)
            self.assertEqual([r["conc"] for r in screen["levels"]], [1, 4, 8])
            for lv in screen["levels"][1:]:
                recs = [r for batch in lv["waves"] for r in batch]
                self.assertEqual([r["key"] for r in recs], screen["baseline_keys"])
                self.assertTrue(all("text" not in r and "chunks" not in r for r in recs))
                self.assertEqual(lv["identical_vs_c1"], 8)
                self.assertGreater(lv["speedup_vs_c1"], 0)
                self.assertGreater(lv["decode_tok_s"], 0)
            self.assertIn("Balanced", registry.table(registry.load(tmp + "/reg")))
            out = io.StringIO()
            report.print_decode(doc, out.write)
            self.assertIn("Fresh prefill", out.getvalue())
            comparison = compare.main(paths)
            self.assertIn("SCREEN ONLY", comparison["verdict"])
            self.assertEqual(comparison["runs"][comparison["A"][0]]["waves"]["4"]["block_tok_s"],
                             screen["levels"][1]["block_tok_s"])
