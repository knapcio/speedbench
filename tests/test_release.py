"""Local release checks with the streaming mock and deterministic timing fixtures."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from speedbench import client, compare, regression, release, report, run, telemetry
from tests.test_e2e_mock import Mock
from tests.test_regressions import finish, text


class ReleaseWorkload(unittest.TestCase):
    def test_release_gate(self):
        server = Mock("--step-ms", "0.1", "--prefill-ms-per-1k", "1", "--prefill-quad", "0", "--early-eos", "0")
        self.addCleanup(server.stop)
        sent = []
        stream = client.stream_chat

        def record(url, body, **kwargs):
            sent.append(body)
            return stream(url, body, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(client, "stream_chat", side_effect=record), \
                patch.object(telemetry, "snapshot", side_effect=[{"gpu_temp_c": 55}, {"gpu_temp_c": 78}]):
            path, = run.main(["--mode", "release-gate", "--url", server.url, "--out", tmp + "/gate.json",
                              "--quiet", "--no-chunks", "--telemetry-local", "--warmup", "0", "--sentinels", "0"])
            doc = json.loads(Path(path).read_text())
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report.main([path])
        self.assertIn("55->78", output.getvalue())
        for field in ("stalls>150ms", "max_gap_ms", "step_ms", "tok/step", "Warm replay", "exact copies"):
            self.assertIn(field, output.getvalue())
        self.assertEqual(doc["summary"]["failed"], 0)
        self.assertEqual(doc["settings"]["contexts"], [8192, 32768, 131072])
        asks = [b for b in sent if b["max_tokens"] in (320, 640, 1024)]
        self.assertEqual({b["chat_template_kwargs"]["enable_thinking"] for b in asks if b["max_tokens"] == 640},
                         {False, True})
        for b in asks:
            if b["max_tokens"] == 1024:
                self.assertTrue(b["chat_template_kwargs"]["enable_thinking"])
            if b["max_tokens"] == 320:
                self.assertTrue(b["tools"])
        self.assertTrue(any(any(m["role"] == "tool" for m in b["messages"]) for b in asks))
        for r in doc["requests"]:
            self.assertNotIn("chunks", r)
            self.assertNotIn("text", r)
            self.assertEqual(r["max_tokens"], r["completion_tokens"])
            self.assertEqual(r["tokens_per_step"], r["tok_per_step"])
            self.assertGreaterEqual(r["max_gap_ms"], r["p95_gap_ms"])
            self.assertIn("transition" if r["category"] == "think-copy" else "json_object", r)
        screen = doc["balanced"]
        self.assertEqual(len(screen["tools"]), 2)
        self.assertEqual([row["conc"] for row in screen["levels"]], [1, 4, 8, 16])
        for row in screen["levels"]:
            self.assertEqual(row["transitions"], row["requests"])
            self.assertIn("stalls_over_150ms", row)
            for batch in row.get("waves", []):
                self.assertTrue(all(r["thinking"] and r["max_tokens"] == 1024 for r in batch))
        self.assertEqual(len({p["salt"] for p in screen["prefill"]}), 3)
        for row in screen["prefill"]:
            self.assertTrue(row["ok"])
            self.assertAlmostEqual(row["prompt_tokens"] / row["context"], 1, delta=0.02)
            self.assertEqual(row["cached_tokens"], 0)
            self.assertGreater(row["warm"]["cached_tokens"], row["prompt_tokens"] * 0.95)

    def test_baseline_only(self):
        server = Mock("--step-ms", "1", "--early-eos", "0", "--max-model-len", "2048")
        self.addCleanup(server.stop)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(telemetry, "snapshot", side_effect=AssertionError):
            path, = run.main(["--mode", "release-gate", "--url", server.url, "--out", tmp + "/short.json",
                              "--levels", "1", "--contexts", "1k,8k", "--skip-tools", "--max-tokens", "64",
                              "--quiet", "--warmup", "0", "--warmup-prefill", "0"])
            doc = json.loads(Path(path).read_text())
        self.assertNotIn("telemetry", doc)
        screen = doc["balanced"]
        self.assertEqual([row["conc"] for row in screen["levels"]], [1])
        self.assertFalse(screen["tools"])
        self.assertTrue(screen["prefill"][0]["warm"]["ok"])
        self.assertTrue(screen["prefill"][1]["skipped"])
        self.assertTrue(all(r["max_tokens"] == 64 for r in doc["requests"]))

    def test_answers_and_options(self):
        body = release.build(skip_tools=True)
        self.assertFalse(body["tools"])
        self.assertFalse(any(p.get("tools") for p in body["prompts"]))
        r = {"ok": True, "text": {"content": '{"x":1}'}, "reasoning_chars": 12}
        release.check_answer(r, body["prompts"][0])
        self.assertTrue(r["json_object"])
        r["text"]["content"] = '{"x":'
        release.check_answer(r, body["prompts"][0])
        self.assertFalse(r["json_object"])
        p = body["pool"][0]
        r["text"]["content"] = p["expected"]
        release.check_answer(r, p)
        self.assertTrue(r["copy_match"] and r["transition"])
        with patch.object(run, "probe_metadata", side_effect=AssertionError), self.assertRaises(SystemExit):
            run.main(["--mode", "release-gate", "--contexts", "0"])


class StreamGaps(unittest.TestCase):
    def test_text_to_text_only(self):
        events = [text(1), {"choices": []}, text(2), text(3), text(4), finish(4)]
        times = iter([0, 2, 2.1, 2.15, 2.16, 2.36, 4, 5])
        data = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data.encode())):
            r = client.stream_chat("http://fixture", {}, clock=lambda: next(times))
        self.assertEqual(r["stalls_over_150ms"], 1)
        self.assertEqual(r["median_step_ms"], 150)
        self.assertEqual(r["max_gap_ms"], 200)
        self.assertEqual(r["p95_gap_ms"], 195)
        self.assertEqual(run.stream_summary([r, r])["stalls_over_150ms"], 2)

    def test_legacy_report(self):
        out = io.StringIO()
        report.print_streams({"requests": [{"kind": "measure", "ok": True, "category": "code"}]}, out.write)
        self.assertEqual(out.getvalue().splitlines()[2].split(), ["code"] + ["-"] * 5)


class Snapshots(unittest.TestCase):
    def test_parsing(self):
        drives = "other\nComposite: +98.0°C\n\nnvme-pci\nAdapter: PCI adapter\nComposite: +42.5°C\n"
        with patch.object(telemetry, "_read", side_effect=["61, 1900\n67, 1700\nN/A, N/A", drives]), \
                patch.object(Path, "read_text", return_value="MemFree: 1 kB\nMemAvailable: 8192 kB\n"):
            data = telemetry.snapshot()
        self.assertEqual(data["gpu_temp_c"], 67)
        self.assertEqual(data["gpu_clock_mhz"], 1700)
        self.assertEqual(data["nvme_temp_c"], 42.5)
        self.assertEqual(data["mem_available_mib"], 8)

    def test_unavailable(self):
        with patch.object(subprocess, "run", side_effect=[FileNotFoundError(), subprocess.TimeoutExpired("sensors", 1)]), \
                patch.object(Path, "read_text", side_effect=PermissionError()):
            data = telemetry.snapshot()
        self.assertTrue(data.pop("thermal_note"))
        self.assertTrue(all(v is None for v in data.values()))


class AnchorCompare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def write(self, name, rate, ttft=0.1, stalls=0):
        requests = [{"key": str(i), "id": str(i), "sha256": str(i), "kind": "measure", "category": "structured",
                     "valid_decode": True, "ok": True, "tok_s": rate + i, "ttft_s": ttft,
                     "stalls_over_150ms": stalls, "repeat": 0} for i in range(6)]
        doc = {"schema": "speedbench-result/1", "label": name, "run_id": name, "block": None,
               "prompt_set": {"version": "test", "sha256": "same"},
               "settings": {"mode": "release-gate", "max_tokens": 1024, "conc": 1, "temperature": 0,
                            "effort": "low", "prime": True},
               "summary": {"requests": 6, "failed": 0, "valid_decode": 6}, "requests": requests,
               "telemetry": {"pre": {"gpu_temp_c": 50}, "post": {"gpu_temp_c": 60}},
               "balanced": {"levels": [{"conc": 4, "block_tok_s": rate, "stalls_over_150ms": stalls}],
                            "prefill": [{"context": 8192, "prefill_tok_s": rate, "ttft_s": ttft,
                                         "warm": {"ttft_s": ttft / 2}}]}}
        path = self.directory / (name + ".json")
        path.write_text(json.dumps(doc))
        return str(path)

    def test_slow_drift_and_ci(self):
        files = [self.write("baseline", 100), self.write("last", 99.6, 0.09), self.write("new", 99.2, 0.1, 1)]
        path = str(self.directory / "result.json")
        with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as exc:
            compare.main(["--anchor", *files, "--fail-on-regression", "--json", path])
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("SLOWER vs anchor", output.getvalue())
        self.assertIn("SLOWER vs previous", output.getvalue())
        self.assertEqual(output.getvalue().count("50->60"), 3)
        checks = json.loads(Path(path).read_text())["release_checks"]
        self.assertEqual(checks["threshold_pct"], 0.5)
        losses = {r["metric"]: r["slower_than"] for r in checks["rows"]}
        for key in ("structured median_tok_s", "c4 block_tok_s", "prefill 8192 prefill_tok_s"):
            self.assertEqual(losses[key], ["anchor"])
        self.assertEqual(losses["prefill 8192 warm ttft_s"], ["previous"])
        self.assertEqual(losses["ALL stalls_over_150ms"], ["anchor", "previous"])

    def test_threshold_and_two_files(self):
        files = [self.write("baseline", 100), self.write("last", 99.8), self.write("new", 99.5)]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            compare.main([*files, "--regression-threshold", "0.5", "--fail-on-regression"])
            result = compare.main(files[1:] + ["--fail-on-regression"])
        self.assertNotIn("SLOWER", output.getvalue())
        self.assertEqual(result["release_checks"]["regressions"], 0)
        self.assertFalse(regression.slower("ttft_s", 0.1, 0.1005, 0.5))
        self.assertTrue(regression.slower("ttft_s", 0.1, 0.1006, 0.5))
        self.assertFalse(regression.slower("ttft_s", None, 2, 0.5))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            compare.main(files + ["--regression-threshold", "nan"])
