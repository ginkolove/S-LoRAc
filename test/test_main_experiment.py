import asyncio
from collections import Counter, defaultdict
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import run_main_experiment as main


class MainExperimentTests(unittest.TestCase):
    def test_dry_run_covers_the_matrix_without_opening_gpus_or_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "new"
            plan = subprocess.check_output([sys.executable, str(Path(main.__file__)), "--output-dir", str(dest),
                                            "--trace-dir", str(dest / "traces"), "--dry-run"], text=True)
            self.assertFalse(dest.exists())
        rows = [shlex.split(row) for row in plan.splitlines() if row.startswith("GPU ")]
        self.assertEqual(Counter(r[1] for r in rows), {"0": 45, "1": 20})
        points = defaultdict(list)
        gpu0_models = []
        for row in rows:
            def flag(key):
                return row[row.index(key) + 1]
            model = Path(flag("--model-dir")).name.split("-")[-1]
            prefix, rate, duration = map(int, (flag("--prefix-len"), flag("--request-rates"), flag("--duration")))
            self.assertEqual(row[1], "1" if model == "30b" else "0")
            if row[1] == "0":
                gpu0_models.append(model)
            self.assertEqual(flag("--adapter-base"), f"dummy-lora-{model}-rank-64")
            self.assertEqual((flag("--num-adapters"), flag("--maf-mapping")), ("128", "top-n"))
            self.assertIn("--dummy-adapters", row)
            self.assertIn("--send-full-prompt", row)
            mode = flag("--mode")
            if mode == "minikv-full_reconstruct":
                self.assertEqual(flag("--full-reconstruct-layout"), "v1cache-jenga2")
            if mode == "impress":
                self.assertEqual(flag("--impress-read-percent"), "60")
            points[model, prefix].append((rate, duration, mode, flag("--workload-trace")))
        self.assertEqual(gpu0_models, ["7b"] * 24 + ["13b"] * 21)
        self.assertEqual(len(points), 16)
        expected = {"7b": [(3, 3, 70), (5, 3, 70), (7, 3, 50), (10, 3, 50), (12, 3, 50), (15, 3, 50)],
                    "13b": [(3, 3, 50), (5, 3, 50), (7, 2, 60), (10, 2, 60), (12, 2, 60)],
                    "30b": [(1, 2, 60), (2, 2, 60), (3, 2, 60), (4, 2, 50), (5, 2, 50)]}
        for model, cases in expected.items():
            for prefix_k, rate, duration in cases:
                rows = points[model, 1000 * prefix_k]
                self.assertEqual({(r, d) for r, d, _, _ in rows}, {(rate, duration)})
                self.assertEqual(len({trace for _, _, _, trace in rows}), 1)
                modes = ["active-reprefill", "impress", "attentionstore"]
                if model != "30b":
                    modes.append("minikv-full_reconstruct")
                if model == "30b" or (model, prefix_k) == ("13b", 12):
                    modes.append("layer_serial_bingxing")
                self.assertEqual([mode for _, _, mode, _ in rows], modes)

    def test_retry_preserves_failed_run_and_reuses_confirmed_result(self):
        async def simulate(cmd, env, log):
            attempt = Path(cmd[-1])
            (attempt / "manifest.json").write_text("{}")
            if attempt.name != "retry-1":
                raise RuntimeError("interrupted")
            (attempt / "rate3_seed42.json").write_text(json.dumps(
                dict(result=dict(valid=True), reset=dict(status="confirmed"))))

        with tempfile.TemporaryDirectory() as directory, patch.object(main, "run_command", side_effect=simulate) as run:
            dest = Path(directory) / "impress"
            args = (dest, ["benchmark", "--mode", "impress"], "digest", 3, {})
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                asyncio.run(main.run_case(*args))
            point = asyncio.run(main.run_case(*args))
            self.assertEqual(point.parent, dest / "retry-1")
            self.assertEqual(asyncio.run(main.run_case(*args)), point)
            self.assertEqual(run.await_count, 2)
            with self.assertRaisesRegex(ValueError, "Configuration changed"):
                asyncio.run(main.run_case(dest, args[1], "new-digest", 3, {}))

    def test_concurrent_preparation_publishes_one_complete_trace(self):
        def command(args, model, prefix, rate, duration, path):
            return [sys.executable, "-c", "import sys; print('frozen', file=open(sys.argv[1], 'x'))", str(path)]

        async def two_preparations(args):
            return await asyncio.wait_for(asyncio.gather(
                *(main.prepare_trace(args, "7b", 3000, 3, 70, {}) for _ in range(2))), timeout=10)

        with tempfile.TemporaryDirectory() as directory, patch.object(main, "trace_command", side_effect=command) as build:
            args = SimpleNamespace(trace_dir=Path(directory), dry_run=False)
            first, second = asyncio.run(two_preparations(args))
            self.assertEqual(first, second)
            self.assertEqual(first.read_text(), "frozen\n")
            self.assertFalse(list(first.parent.glob(".trace.*.json")))
            build.assert_called_once()

    def test_summary_uses_total_throughput_and_client_latency_in_milliseconds(self):
        result = dict(valid=True, completed_requests=4, total_requests=4, completed_req_per_s_total=1,
                      output_tokens_per_s_total=20, ttft_mean=0.25, ttft_p95=0.75,
                      tpot_mean_ms=35.5, tpot_request_count=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rate3_seed42.json"
            path.write_text(json.dumps(dict(trace_sha256="abc", result=result, reset=dict(status="confirmed"),
                                            runtime=dict(prefix_cache_stats=dict(host_prefix_entries=2)))))
            (path.parent / "manifest.json").write_text(json.dumps(dict(config=dict(num_token=125000))))
            row = main.result_row(path, "abc", 0, "7b", 3000, 3, 70, "attentionstore")
            self.assertEqual([row[k] for k in ("req_s", "output_tok_s", "ttft_mean_ms", "ttft_p95_ms",
                                               "tpot_mean_ms", "tpot_request_count", "host_kv_physical_entries")],
                             [1, 20, 250, 750, 35.5, 3, 2])
            with self.assertRaisesRegex(ValueError, "mismatched replay"):
                main.result_row(path, "other", 0, "7b", 3000, 3, 70, "attentionstore")
