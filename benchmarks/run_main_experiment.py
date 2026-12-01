"""Run the 128 rank-64 LoRA prefix sweep on physical GPUs 0 and 1."""

import argparse
import asyncio
from contextlib import ExitStack
import csv
import fcntl
from itertools import count
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.lmsys_maf_trace import load_trace, validate_run


TRACE_ROOT = ROOT / "benchmarks/results/main_maf_top128_traces"
QUEUES = {0: ("7b", "13b"), 1: ("30b",)}
OREO_7B13B_QUEUES = {0: ("7b",), 1: ("13b",)}
# Each row specifies prefix tokens, offered requests/second and sending seconds.
POINTS = {
    "7b": ((3000, 3, 70), (5000, 3, 70), (7000, 3, 50), (10000, 3, 50), (12000, 3, 50), (15000, 3, 50)),
    "13b": ((3000, 3, 50), (5000, 3, 50), (7000, 2, 60), (10000, 2, 60), (12000, 2, 60)),
    "30b": ((1000, 2, 60), (2000, 2, 60), (3000, 2, 60), (4000, 2, 50), (5000, 2, 50)),
}
FIELDS = ("gpu", "model", "prefix_tokens", "method", "rate_req_s", "send_s", "completed_requests",
          "req_s", "output_tok_s", "ttft_mean_ms", "ttft_p95_ms", "tpot_mean_ms", "tpot_request_count",
          "pool_tokens", "host_kv_physical_entries", "trace_sha256", "point_file")


def methods(model, prefix, cpu_gb):
    yield "re-prefill", ["--mode", "active-reprefill"]
    yield "impress", ["--mode", "impress", "--impress-read-percent", "60", "--cpu-prefix-pool-gb", str(cpu_gb)]
    yield "attentionstore", ["--mode", "attentionstore", "--cpu-prefix-pool-gb", str(cpu_gb)]
    if model != "30b":
        yield "oreo-jenga2", ["--mode", "minikv-full_reconstruct", "--full-reconstruct-layout",
                              "v1cache-jenga2", "--reuse-next-reconstructed"]
    if model == "30b" or (model, prefix) == ("13b", 12000):
        yield "oreo-layer-serial", ["--mode", "layer_serial_bingxing"]


def pool_tokens(model):
    return int(subprocess.check_output(
        ["bash", "-c", 'source benchmarks/llama_memory_budget.sh\nllama_memory_budget "$1"\necho "$LLAMA_POOL_TOKENS"',
         "llama_memory_budget", model], cwd=ROOT, text=True))


def trace_command(args, model, prefix, rate, duration, path):
    return [os.environ.get("SLORA_TRACE_PYTHON", sys.executable), "-u", "benchmarks/prepare_lmsys_maf_trace.py",
            "--dataset", str(args.data_root / "LMSYS-33K"), "--tokenizer", str(args.data_root / f"Llama-{model}"),
            "--maf-file", str(args.data_root / "MAF/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"),
            "--maf-member", "invocations_per_function_md.anon.d01.csv", "--adapter-profile", "maf",
            "--maf-mapping", "top-n", "--num-adapters", "128", "--prefix-len", str(prefix),
            "--request-rate", str(rate), "--duration", str(duration), "--seed", "42", "--data-seed", "42",
            "--output", str(path)]


def replay_command(args, gpu, model, prefix, rate, duration, pool, trace, name, options):
    # The existing re-prefill baseline reserves extra VRAM for the long-prefix FFN.
    # All methods on a model retain the same prefill scheduling limit.
    slots = {"7b": 120000, "13b": 62000}.get(model, pool) if name == "re-prefill" else pool
    return [sys.executable, "-u", "benchmarks/lowra_saturation_exp.py", *options,
            "--model-dir", str(args.data_root / f"Llama-{model}"), "--dummy-adapters",
            "--adapter-base", f"dummy-lora-{model}-rank-64", "--num-adapters", "128",
            "--prefix-len", str(prefix), "--num-token", str(slots), "--batch-max-tokens", str(pool),
            "--scheduler", "online", "--workload-trace", str(trace), "--adapter-profile", "maf",
            "--maf-mapping", "top-n", "--data-seed", "42", "--seeds", "42", "--model-seed", "42",
            "--generation-mode", "trace", "--request-rates", str(rate), "--duration", str(duration),
            "--warmup", "0", "--steady-end", str(duration), "--preflight-requests", "2", "--send-full-prompt",
            "--startup-timeout", "3600", "--request-timeout", "86400", "--drain-timeout", "86400",
            "--port", str(19880 + gpu), "--nccl-port", str(39880 + gpu),
            "--internal-port-start", str(49880 + 8 * gpu)]


async def run_command(command, env, log):
    with log.open("a") as output:
        print(shlex.join(command), file=output, flush=True)
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            if child.poll() is None:
                child.terminate()
            while child.poll() is None:
                await asyncio.sleep(0.5)
            raise
    if child.returncode:
        raise RuntimeError(f"exit {child.returncode}, see {log}")


async def prepare_trace(args, model, prefix, rate, duration, env):
    directory = args.trace_dir / model / f"p{prefix}_r{rate}_t{duration}"
    path = directory / "trace.json"
    if args.dry_run:
        print(shlex.join(trace_command(args, model, prefix, rate, duration, path)))
        return path
    directory.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with (directory / ".prepare.lock").open("a") as lock:
            # Other output roots may share the same frozen traces.
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.5)
            if not path.exists():
                print(f"Preparing {path}", flush=True)
                temporary = directory / f".trace.{uuid4().hex}.json"
                try:
                    await run_command(trace_command(args, model, prefix, rate, duration, temporary),
                                      dict(env, CUDA_VISIBLE_DEVICES=""), directory / "prepare.log")
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
    return path


def trace_digest(args, path, model, prefix, rate, duration):
    trace, digest = load_trace(path)
    validate_run(trace, SimpleNamespace(
        adapter_profile="maf", maf_mapping="top-n", data_seed=42, num_adapters=128,
        prefix_len=prefix, duration=duration, max_context_len=trace["config"]["max_context_len"],
        model_dir=str(args.data_root / f"Llama-{model}"), request_rates=[rate], seeds=[42],
        cv=1, measure_saturation=False))
    return digest


async def run_case(dest, command, digest, rate, env):
    dest.mkdir(parents=True, exist_ok=True)
    spec = dest / "invocation.json"
    expected = dict(argv=command, trace_sha256=digest)
    if spec.exists():
        if json.loads(spec.read_text()) != expected:
            raise ValueError(f"Configuration changed in {dest}. Choose another output directory.")
    else:
        if (dest / "manifest.json").exists() or any(dest.glob("rate*_seed*.json")):
            raise ValueError(f"Existing replay without a matching invocation in {dest}")
        temporary = spec.with_suffix(".tmp")
        temporary.write_text(json.dumps(expected, indent=2) + "\n")
        temporary.replace(spec)

    for index in count():
        attempt = dest if index == 0 else dest / f"retry-{index}"
        point = attempt / f"rate{rate}_seed42.json"
        if point.is_file():
            previous = json.loads(point.read_text())
            if previous["result"]["valid"] and previous.get("reset", {}).get("status") == "confirmed":
                return point
        elif not (attempt / "manifest.json").exists():
            attempt.mkdir(exist_ok=True)
            await run_command([*command, "--output-dir", str(attempt)], env, attempt / "replay.log")
            return point
        # Preserve failed and interrupted attempts beside the next fresh run.


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def result_row(path, digest, gpu, model, prefix, rate, duration, name):
    point = json.loads(path.read_text())
    result = point["result"]
    if (point["trace_sha256"] != digest or not result["valid"] or point["reset"]["status"] != "confirmed"
            or result["completed_requests"] != result["total_requests"]):
        raise ValueError(f"Invalid or mismatched replay in {path}")
    config = json.loads((path.parent / "manifest.json").read_text())["config"]
    stats = point.get("runtime", {}).get("prefix_cache_stats") or {}
    return dict(gpu=gpu, model=model, prefix_tokens=prefix, method=name, rate_req_s=rate, send_s=duration,
                completed_requests=result["completed_requests"], req_s=result["completed_req_per_s_total"],
                output_tok_s=result["output_tokens_per_s_total"], ttft_mean_ms=1000 * result["ttft_mean"],
                ttft_p95_ms=1000 * result["ttft_p95"], tpot_mean_ms=result["tpot_mean_ms"],
                tpot_request_count=result["tpot_request_count"], pool_tokens=config["num_token"],
                host_kv_physical_entries=stats.get("host_prefix_entries"), trace_sha256=digest, point_file=str(path))


async def run_queue(args, gpu):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SLORA_STREAMED_IO_NVTX="0",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if not (args.prepare_only or args.dry_run):
        uuid = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
        if not uuid.startswith("GPU-") or len(uuid.splitlines()) != 1:
            raise RuntimeError(f"Cannot identify physical GPU {gpu}")
        # Each replay has its own client process, so its release check only holds
        # this GPU's queue. Launch controls also apply when resuming old invocations.
        env.update(CUDA_VISIBLE_DEVICES=uuid,
                   SLORA_BENCHMARK_GPU_RELEASE_TIMEOUT=str(args.gpu_release_timeout),
                   SLORA_BENCHMARK_GPU_IDLE_MAX_MIB=str(args.gpu_idle_max_mib))
    rows = []
    queues = OREO_7B13B_QUEUES if args.oreo_7b13b else QUEUES
    for model in queues[gpu]:
        pool = pool_tokens(model)
        for prefix, rate, duration in POINTS[model]:
            trace = await prepare_trace(args, model, prefix, rate, duration, env)
            digest = "" if args.dry_run else trace_digest(args, trace, model, prefix, rate, duration)
            if args.prepare_only:
                continue
            for name, options in methods(model, prefix, args.cpu_prefix_pool_gb):
                if args.oreo_7b13b:
                    if not name.startswith("oreo-"):
                        continue
                    options = [*options, "--reconstruction-kernel", "bounded", "--reconstruction-rank", "64"]
                dest = args.output_dir / model / f"p{prefix}" / name
                command = replay_command(args, gpu, model, prefix, rate, duration, pool, trace, name, options)
                if args.dry_run:
                    print(f"GPU {gpu}  {shlex.join([*command, '--output-dir', str(dest)])}")
                    continue
                print(f"GPU {gpu}  {model}  P={prefix}  {name}  {dest}", flush=True)
                point = await run_case(dest, command, digest, rate, env)
                rows.append(result_row(point, digest, gpu, model, prefix, rate, duration, name))
                write_csv(args.output_dir / f"gpu{gpu}.csv", rows)
    return rows


async def main(args):
    gpus = tuple(QUEUES) if args.gpu is None else (args.gpu,)
    task = asyncio.current_task()
    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
    with ExitStack() as locks:
        if not (args.dry_run or args.prepare_only):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for gpu in gpus:
                lock = locks.enter_context((args.output_dir / f".gpu{gpu}.lock").open("a"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f"GPU {gpu}'s queue in {args.output_dir} is already running")
        results = await asyncio.gather(*(run_queue(args, gpu) for gpu in gpus), return_exceptions=True)
        errors = [f"GPU {gpu}: {value}" for gpu, value in zip(gpus, results) if isinstance(value, BaseException)]
        if errors:
            raise SystemExit("\n".join(errors))
        if len(gpus) == 2 and not (args.dry_run or args.prepare_only):
            write_csv(args.output_dir / "summary.csv", results[0] + results[1])
            print(args.output_dir / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Frozen traces are reusable. To build missing traces, SLORA_TRACE_PYTHON can select "
        "a separate interpreter with pyarrow and transformers."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=tuple(QUEUES), help="Run only this GPU's queue.")
    parser.add_argument("--oreo-7b13b", action="store_true",
                        help="Run rank-64 bounded Oreo only: 7B on GPU 0 and 13B on GPU 1, "
                             "including the 13B 12K layer-serial comparison.")
    parser.add_argument("--trace-dir", type=Path, default=TRACE_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/data/hub"))
    parser.add_argument("--cpu-prefix-pool-gb", type=int,
                        help="Optional upper bound in decimal GB per host KV bank. By default "
                             "each worker sizes its bank according to available RAM.")
    parser.add_argument("--gpu-release-timeout", type=int, default=300,
                        help="Seconds to wait for the target GPU to be idle before each server start (default 300).")
    parser.add_argument("--gpu-idle-max-mib", type=int, default=512,
                        help="Require zero compute PIDs and at most this many MiB used in two samples "
                             "2 seconds apart (default 512 MiB).")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without files or GPUs.")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare the frozen workloads on CPU.")
    args = parser.parse_args()
    if args.gpu_release_timeout <= 2 or args.gpu_idle_max_mib < 0:
        parser.error("--gpu-release-timeout must exceed the 2-second sample interval "
                     "and --gpu-idle-max-mib must be nonnegative")
    if args.cpu_prefix_pool_gb is None:
        # Both workers clamp this machine-wide ceiling against live RAM and cgroup
        # limits after loading the model/adapters and again during bank capture.
        physical_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        args.cpu_prefix_pool_gb = (physical_bytes + 10**9 - 1) // 10**9
    elif args.cpu_prefix_pool_gb < 1:
        parser.error("--cpu-prefix-pool-gb must be at least 1")
    args.output_dir, args.trace_dir, args.data_root = (p.resolve() for p in
                                                      (args.output_dir, args.trace_dir, args.data_root))
    try:
        asyncio.run(main(args))
    except (asyncio.CancelledError, KeyboardInterrupt):
        raise SystemExit(130)
