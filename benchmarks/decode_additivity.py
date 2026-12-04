"""Test whether warm serial decode costs one full-cache-hit step plus prefix reconstruction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import multiprocessing
import os
from pathlib import Path
import random
from statistics import fmean
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lowra_layer_profile import build_server, run_round
from slora.common.prefix_modes import FULL_RECONSTRUCT, LAYER_SERIAL_BINGXING, V1CACHE_JENGA2


class ReconstructionTimer:
    """Time exactly one batched K/V reconstruction region per layer per decode step."""

    def __init__(self, profiler, steps, layers):
        import torch

        self.profiler = profiler
        self.steps = steps
        self.count = 0
        self.regions = []
        for step in range(steps):
            for layer in range(layers):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                # CUDA events are initialized lazily. Create them outside the measured window.
                start.record()
                end.record()
                self.regions.append((f"decode_{step}", layer, start, end))

    def measure(self, name, layer_id, stream=None):
        if name == "reconstruct" and self.profiler.phase != "prefill":
            return self.record(layer_id, stream)
        return nullcontext()

    @contextmanager
    def record(self, layer, stream):
        if self.count == len(self.regions):
            raise RuntimeError("recorded more reconstruction regions than decode steps times layers")
        phase, expected, start, end = self.regions[self.count]
        if (phase, expected) != (self.profiler.phase, layer):
            raise RuntimeError(f"unexpected reconstruction at {self.profiler.phase}, layer {layer}")
        self.count += 1
        start.record(stream)
        try:
            yield
        finally:
            end.record(stream)

    def ms_per_step(self):
        if self.count != len(self.regions):
            raise RuntimeError(f"recorded {self.count} of {len(self.regions)} reconstruction regions")
        return sum(start.elapsed_time(end) for _, _, start, end in self.regions) / self.steps


def measure_mode(args, mode, probe_first):
    import torch

    full = mode == FULL_RECONSTRUCT
    fixture = SimpleNamespace(
        mode=mode, model_dir=args.model_dir, adapter_base=f"dummy-lora-13b-rank-{args.rank}",
        dummy=False, smoke=False, nonzero_prefix=True, seed=args.seed, rank=args.rank,
        prefix_len=args.prefix_len, query_len=max(args.query_lens), output_len=args.steps + 1,
        batch_size=args.batch_size, unique_loras=args.unique_loras, num_adapters=args.unique_loras,
        full_reconstruct_layout=V1CACHE_JENGA2 if full else "resident",
        reconstruction_kernel="bounded", reconstruction_rank=args.rank,
    )
    server, profiler, requests, config = build_server(fixture, dummy_adapters=True, performance_long_context=True)
    for req, length in zip(requests, args.query_lens):
        req["input_id"] = req["input_id"][:length]
    server.lowra_runtime.profiler = None
    for _ in range(args.warmup):
        run_round(server, profiler, requests, fixture.output_len, require_resident_decode=True)

    timer = None if full else ReconstructionTimer(profiler, args.steps, config["num_hidden_layers"])
    arms = ["full"] if full else (["probe", "serial"] if probe_first else ["serial", "probe"])
    row = {}
    reference = None
    for arm in arms:
        server.lowra_runtime.profiler = timer if arm == "probe" else None
        timing, _, ids = run_round(server, profiler, requests, fixture.output_len, require_resident_decode=True)
        if len(ids) != len(requests) or any(len(tokens) != length + fixture.output_len
                                            for tokens, length in zip(ids, args.query_lens)):
            raise RuntimeError("unexpected request length after decode")
        generated = [tokens[-fixture.output_len:] for tokens in ids]
        if reference is not None and reference != generated:
            raise RuntimeError("reconstruction instrumentation changed the greedy token trajectory")
        reference = generated
        row[arm + "_ms"] = timing["decode_ms"] / args.steps
        if arm == "probe":
            row["reconstruct_ms"] = timer.ms_per_step()
    return row, reference, dict(gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                                layers=config["num_hidden_layers"], torch_version=str(torch.__version__),
                                triton_version=__import__("triton").__version__)


def mean_ci(values, seed):
    """Percentile bootstrap of the mean, resampling whole matched blocks."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(10000))
    return [samples[249], samples[9749]]


def summarize(rows, seed, tolerance):
    error = [row["error_pct"] for row in rows]
    disturbance = [row["probe_shift_pct"] for row in rows]
    error_ci, probe_ci = mean_ci(error, seed), mean_ci(disturbance, seed)
    verdict = "inconclusive"
    if probe_ci and -tolerance <= probe_ci[0] and probe_ci[1] <= tolerance:
        if -tolerance <= error_ci[0] and error_ci[1] <= tolerance:
            verdict = "within_tolerance"
        elif error_ci[1] < -tolerance or error_ci[0] > tolerance:
            verdict = "outside_tolerance"
    return dict(means_ms_per_step={key: fmean(row[key] for row in rows)
                                   for key in ("full_ms", "serial_ms", "gap_ms", "reconstruct_ms",
                                               "predicted_ms", "residual_ms", "probe_ms")},
                mean_error_pct=fmean(error), mean_error_ci95_pct=error_ci,
                mean_abs_error_ms=fmean(abs(row["residual_ms"]) for row in rows),
                mean_probe_shift_pct=fmean(disturbance), mean_probe_shift_ci95_pct=probe_ci,
                tolerance_pct=tolerance, verdict=verdict)


def paired_row(full, serial):
    row = {**full, **serial}
    row["gap_ms"] = row["serial_ms"] - row["full_ms"]
    row["predicted_ms"] = row["full_ms"] + row["reconstruct_ms"]
    row["residual_ms"] = row["serial_ms"] - row["predicted_ms"]
    row["error_pct"] = 100 * row["residual_ms"] / row["serial_ms"]
    row["probe_shift_pct"] = 100 * (row["probe_ms"] - row["serial_ms"]) / row["serial_ms"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="/data/lrc/hub/Llama-13b")
    parser.add_argument("--prefix-len", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--unique-loras", type=int, default=4)
    parser.add_argument("--rank", type=int, choices=(8, 16, 32, 64), default=64)
    parser.add_argument("--query-lens", nargs="+", type=int, default=[128],
                        help="Private prompt lengths. Supply one length or one per request.")
    parser.add_argument("--steps", type=int, default=32, help="Decode steps after prefill in each replay.")
    parser.add_argument("--blocks", type=int, default=12, help="Paired full/serial measurement blocks.")
    parser.add_argument("--warmup", type=int, default=2, help="Untimed rounds in each fresh worker.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance-pct", type=float, default=5.0)
    parser.add_argument("--output", type=Path, help="Save the individual matched blocks and summary as JSON.")
    args = parser.parse_args()
    if not 1 <= args.unique_loras <= args.batch_size:
        parser.error("--unique-loras must be between 1 and --batch-size")
    if min(args.prefix_len, args.steps, args.blocks, args.warmup, *args.query_lens) <= 0:
        parser.error("lengths, blocks and warmup must be positive")
    if not 0 < args.tolerance_pct < 100:
        parser.error("--tolerance-pct must be between 0 and 100")
    if len(args.query_lens) == 1:
        args.query_lens *= args.batch_size
    if len(args.query_lens) != args.batch_size:
        parser.error("supply one private length or one per request")

    rows = []
    modes = [FULL_RECONSTRUCT, LAYER_SERIAL_BINGXING]
    for block in range(args.blocks):
        order = modes if block % 2 == 0 else modes[::-1]
        results = {}
        for mode in order:
            # Releasing the worker releases its entire KV pool before loading the other mode.
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
                results[mode] = worker.submit(measure_mode, args, mode, block % 4 >= 2).result()
        full, full_ids, environment = results[FULL_RECONSTRUCT]
        serial, serial_ids, serial_environment = results[LAYER_SERIAL_BINGXING]
        if full_ids != serial_ids or environment != serial_environment:
            raise RuntimeError("paired replays differ in generated tokens or execution environment")
        row = dict(block=block, mode_order=order, probe_first=block % 4 >= 2, **paired_row(full, serial))
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = summarize(rows, args.seed, args.tolerance_pct)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        config = dict(vars(args), output=str(args.output))
        args.output.write_text(json.dumps(dict(config=config, environment=environment, blocks=rows,
                                               summary=summary), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
