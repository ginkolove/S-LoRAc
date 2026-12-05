import asyncio
from collections import Counter, defaultdict
import csv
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
    def test_short_reprefill_uses_gpu1_and_forwards_host_weight_limit(self):
        cmd = [sys.executable, main.__file__, "--reprefill-30b-short", "--dummy-lora-host-gib", "40",
               "--dry-run", "--output-dir", "/unused"]
        rows = [shlex.split(line) for line in subprocess.check_output(cmd, text=True).splitlines()
                if line.startswith("GPU ")]
        self.assertEqual(len(rows), 4)
        for row, prefix in zip(rows, (2000, 3000, 4000, 5000)):
            self.assertEqual(row[:2], ["GPU", "1"])
            trace = main.TRACE_ROOT / "30b" / f"p{prefix}_r2_t10/trace.json"
            for flag, expected in (("--workload-trace", str(trace)), ("--mode", "active-reprefill"),
                                   ("--adapter-base", "dummy-lora-30b-rank-64"), ("--num-adapters", "128"),
                                   ("--request-rates", "2"), ("--duration", "10"), ("--prefix-len", str(prefix)),
                                   ("--dummy-lora-host-gib", "40"), ("--port", "19891")):
                self.assertEqual(row[row.index(flag) + 1], expected)

    def test_hcache_only_runs_19_frozen_traces_on_gpu0_at_rank32(self):
        command = [sys.executable, main.__file__, "--dry-run", "--gpu", "0", "--output-dir", "/unused",
                   "--hcache-only", "/unused/spill", "--lora-rank", "32"]
        rows = [shlex.split(line) for line in subprocess.check_output(command, text=True).splitlines()]
        lengths_k = {"7b": (1, 3, 5, 7, 10, 12, 15), "13b": (1, 3, 5, 7, 10, 12, 13), "30b": (1, 2, 3, 4, 5)}
        points = [(model, k * 1000) for model, lengths in lengths_k.items() for k in lengths]
        self.assertEqual(len(rows), len(points))
        for row, (model, prefix) in zip(rows, points):
            self.assertEqual(row[:2], ["GPU", "0"])
            self.assertIn("--hcache-share-ssd", row)
            trace = main.TRACE_ROOT / model / f"p{prefix}_r3_t60/trace.json"
            for flag, expected in (("--mode", "hcache"), ("--adapter-base", f"dummy-lora-{model}-rank-32"),
                                   ("--workload-trace", str(trace)), ("--prefix-len", str(prefix)),
                                   ("--prefix-ssd-dir", "/unused/spill"), ("--num-adapters", "128"),
                                   ("--request-rates", "3"), ("--duration", "60")):
                self.assertEqual(row[row.index(flag) + 1], expected)

    def test_paired_oreo_matches_both_gpu0_baseline_queues(self):
        base = [sys.executable, main.__file__, "--dry-run", "--output-dir", "/unused"]

        def rows(*options):
            plan = subprocess.check_output([*base, *options], text=True)
            return [shlex.split(line) for line in plan.splitlines() if line.startswith("GPU ")]

        short = rows("--ssd-baselines", "/unused/spill")
        long = rows("--ssd-baselines", "/unused/spill", "--long-prefixes")
        oreo = rows("--paired-oreo")
        for row in oreo:
            self.assertEqual(row[1], "0")
            self.assertEqual(row[row.index("--reconstruction-kernel") + 1], "bounded")
            self.assertEqual(row[row.index("--reconstruction-rank") + 1], "64")
            self.assertNotIn("--prefix-ssd-dir", row)

        paired_flags = ("--model-dir", "--prefix-len", "--workload-trace", "--request-rates",
                        "--duration", "--num-adapters", "--adapter-base", "--generation-mode")

        def workload(row):
            return tuple(row[row.index(flag) + 1] for flag in paired_flags)

        self.assertEqual({workload(row) for row in oreo}, {workload(row) for row in short + long})
        self.assertEqual(len(oreo), 20)
        modes = defaultdict(list)
        for row in oreo:
            model, prefix, *_ = workload(row)
            modes[Path(model).name, prefix].append(row[row.index("--mode") + 1])
        self.assertEqual(modes["Llama-13b", "12000"], ["minikv-full_reconstruct", "layer_serial_bingxing"])
        self.assertEqual(modes["Llama-13b", "13000"], ["layer_serial_bingxing"])
        self.assertTrue(all(value == ["layer_serial_bingxing"] for (model, _), value in modes.items()
                            if model == "Llama-30b"))
        self.assertEqual(len(rows("--paired-oreo", "--long-prefixes")), 5)

        rank32 = rows("--paired-oreo", "--lora-rank", "32")
        expanded = rows("--paired-oreo", "--lora-rank", "32", "--extra-oreo-layer-serial")
        self.assertEqual(len(expanded), 22)
        self.assertEqual(set(map(workload, expanded)), set(map(workload, rank32)))
        expanded_modes = defaultdict(list)
        for row in expanded:
            model, prefix, *_ = workload(row)
            self.assertEqual(row[1], "0")
            self.assertEqual(row[row.index("--reconstruction-kernel") + 1], "bounded")
            self.assertEqual(row[row.index("--reconstruction-rank") + 1], "32")
            self.assertEqual(row[row.index("--adapter-base") + 1],
                             f"dummy-lora-{Path(model).name.removeprefix('Llama-')}-rank-32")
            expanded_modes[Path(model).name, prefix].append(row[row.index("--mode") + 1])
        for point in (("Llama-7b", "15000"), ("Llama-13b", "10000")):
            modes[point].append("layer_serial_bingxing")
        self.assertEqual(expanded_modes, modes)

        count_sweep = rows("--oreo-adapter-count", "200")
        expected = {point: variants for point, variants in modes.items()
                    if point[0] in ("Llama-7b", "Llama-13b") and int(point[1]) >= 3000}
        actual = defaultdict(list)
        for row in count_sweep:
            model, prefix, trace, rate, duration, count, adapter, generation = workload(row)
            name = Path(model).name
            self.assertEqual((row[1], count, rate, duration), ("0", "200", "3", "60"))
            self.assertEqual(Path(trace), main.TRACE_ROOT / name.removeprefix("Llama-") / f"p{prefix}_r3_t60/trace.json")
            actual[name, prefix].append(row[row.index("--mode") + 1])
        self.assertEqual(actual, expected)

    def test_gpu1_reprefill_reuses_the_gpu0_traces_in_order(self):
        base = [sys.executable, main.__file__, "--dry-run", "--output-dir", "/unused"]

        def rows(*options):
            plan = subprocess.check_output([*base, *options], text=True)
            return [shlex.split(line) for line in plan.splitlines() if line.startswith("GPU ")]

        for options, case_count in (((), 15), (("--long-prefixes",), 4)):
            paired = rows("--paired-reprefill", *options)
            reference = rows("--ssd-baselines", "/unused/spill", *options)
            self.assertEqual(len(paired), case_count)
            self.assertEqual(len(reference), case_count * 2)
            if options:
                self.assertEqual([(Path(row[row.index("--model-dir") + 1]).name,
                                   row[row.index("--prefix-len") + 1]) for row in paired],
                                 [("Llama-7b", "12000"), ("Llama-7b", "15000"),
                                  ("Llama-13b", "12000"), ("Llama-13b", "13000")])
            for row, first, second in zip(paired, reference[::2], reference[1::2]):
                self.assertEqual(row[1], "1")
                self.assertEqual(row[row.index("--mode") + 1], "active-reprefill")
                self.assertNotIn("--prefix-ssd-dir", row)
                self.assertEqual((row[row.index("--request-rates") + 1], row[row.index("--duration") + 1]), ("3", "60"))
                for flag in ("--model-dir", "--prefix-len", "--workload-trace", "--request-rates", "--duration",
                             "--num-adapters", "--adapter-base", "--generation-mode"):
                    value = row[row.index(flag) + 1]
                    self.assertEqual(value, first[first.index(flag) + 1])
                    self.assertEqual(value, second[second.index(flag) + 1])
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(trace_dir=Path(directory), dry_run=False)
            with self.assertRaises(FileNotFoundError):
                asyncio.run(main.prepare_trace(args, "7b", 1000, 3, 60, {}, existing_only=True))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_ssd_queue_runs_only_paired_gpu0_points(self):
        command = [sys.executable, main.__file__, "--dry-run", "--output-dir", "/unused",
                   "--ssd-baselines", "/unused/spill"]
        plan = subprocess.check_output(command, text=True)
        rows = [shlex.split(line) for line in plan.splitlines() if line.startswith("GPU ")]
        self.assertEqual(len(rows), 30)
        for first, second in zip(rows[::2], rows[1::2]):
            for row, mode in ((first, "attentionstore"), (second, "impress")):
                self.assertEqual(row[1], "0")
                for key, value in (("--request-rates", "3"), ("--duration", "60"), ("--prefix-ssd-dir", "/unused/spill"),
                                   ("--mode", mode)):
                    self.assertEqual(row[row.index(key) + 1], value)
            self.assertEqual(first[first.index("--workload-trace")+1], second[second.index("--workload-trace")+1])
        self.assertEqual([Path(row[row.index("--model-dir") + 1]).name for row in rows],
                         ["Llama-7b"] * 10 + ["Llama-13b"] * 10 + ["Llama-30b"] * 10)

    def test_paired_frozen_baselines_cover_7b_and_13b_from_3k(self):
        argv = [sys.executable, main.__file__, "--dry-run", "--output-dir", "/unused",
                "--paired-baselines-7b13b", "/unused/spill", "--num-adapters", "200", "--lora-rank", "64"]
        rows = [shlex.split(line) for line in subprocess.check_output(argv, text=True).splitlines()]
        cases = defaultdict(list)
        for row in rows:
            def flag(name):
                return row[row.index(name) + 1]

            self.assertEqual(row[:2], ["GPU", "0"])
            model = Path(flag("--model-dir")).name.removeprefix("Llama-")
            prefix = int(flag("--prefix-len"))
            mode = flag("--mode")
            cases[model, prefix].append(mode)
            self.assertEqual((flag("--num-adapters"), flag("--request-rates"), flag("--duration")),
                             ("200", "3", "60"))
            self.assertEqual(Path(flag("--workload-trace")), main.TRACE_ROOT / model / f"p{prefix}_r3_t60/trace.json")
            if mode == "active-reprefill":
                self.assertNotIn("--prefix-ssd-dir", row)
            else:
                self.assertEqual(flag("--prefix-ssd-dir"), "/unused/spill")
            self.assertEqual("--hcache-share-ssd" in row, mode == "hcache")
        expected = {"7b": (3000, 5000, 7000, 10000, 12000, 15000), "13b": (3000, 5000, 7000, 10000, 12000, 13000)}
        self.assertEqual(cases, {(model, prefix): ["active-reprefill", "attentionstore", "hcache"]
                                 for model, prefixes in expected.items() for prefix in prefixes})

    def test_mixed_csv_adds_ssd_fields_after_reprefill_completes_first(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "gpu0.csv"
            re_prefill = dict(method="re-prefill", completed_requests=190)
            attentionstore = dict(method="attentionstore", completed_requests=190, ssd_logical_entries=12,
                                  ssd_physical_entries=1)
            main.write_csv(dest, [re_prefill, attentionstore])
            with dest.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["method"] for r in rows], ["re-prefill", "attentionstore"])
            self.assertEqual([r["ssd_logical_entries"] for r in rows], ["", "12"])

    def test_dry_run_covers_the_matrix_without_opening_gpus_or_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "new"
            plan = subprocess.check_output([sys.executable, str(Path(main.__file__)), "--output-dir", str(dest),
                                            "--trace-dir", str(dest / "traces"), "--dry-run"], text=True)
            self.assertFalse(dest.exists())
        rows = [shlex.split(row) for row in plan.splitlines() if row.startswith("GPU ")]
        self.assertEqual(Counter(r[1] for r in rows), {"0": 40, "1": 20})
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
        self.assertEqual(gpu0_models, ["7b"] * 20 + ["13b"] * 20)
        self.assertEqual(len(points), 15)
        expected = {"7b": [(1, 3, 70), (3, 3, 70), (5, 3, 70), (7, 3, 50), (10, 3, 50)],
                    "13b": [(1, 3, 50), (3, 3, 50), (5, 3, 50), (7, 2, 60), (10, 2, 60)],
                    "30b": [(1, 2, 60), (2, 2, 60), (3, 2, 60), (4, 2, 50), (5, 2, 50)]}
        for model, cases in expected.items():
            for prefix_k, rate, duration in cases:
                rows = points[model, 1000 * prefix_k]
                self.assertEqual({(r, d) for r, d, _, _ in rows}, {(rate, duration)})
                self.assertEqual(len({trace for _, _, _, trace in rows}), 1)
                modes = ["active-reprefill", "impress", "attentionstore"]
                if model != "30b":
                    modes.append("minikv-full_reconstruct")
                else:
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
