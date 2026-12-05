"""Run the main prefix sweeps and paired sensitivity experiments."""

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
from slora.common.prefix_modes import PAGED_RECONSTRUCTION_RANKS, add_dummy_lora_host_argument


TRACE_ROOT = ROOT / "benchmarks/results/main_maf_top128_traces"
QUEUES = {0: ("7b", "13b"), 1: ("30b",)}
OREO_7B13B_QUEUES = {0: ("7b",), 1: ("13b",)}
# Each row specifies prefix tokens, offered requests/second and sending seconds.
POINTS = {
    "7b": ((1000, 3, 70), (3000, 3, 70), (5000, 3, 70), (7000, 3, 50), (10000, 3, 50)),
    "13b": ((1000, 3, 50), (3000, 3, 50), (5000, 3, 50), (7000, 2, 60), (10000, 2, 60)),
    "30b": ((1000, 2, 60), (2000, 2, 60), (3000, 2, 60), (4000, 2, 50), (5000, 2, 50)),
}
LONG_PREFIX_POINTS = {
    "7b": ((12000, 3, 60), (15000, 3, 60)),
    "13b": ((12000, 3, 60), (13000, 3, 60)),
}
SHORT_30B_REPREFILL = {"30b": tuple((prefix, 2, 10) for prefix in (2000, 3000, 4000, 5000))}
FIELDS = ("gpu", "model", "prefix_tokens", "method", "rate_req_s", "send_s", "completed_requests",
          "req_s", "output_tok_s", "ttft_mean_ms", "ttft_p95_ms", "tpot_mean_ms", "tpot_request_count",
          "pool_tokens", "host_kv_physical_entries", "trace_sha256", "point_file")
SSD_FIELDS = ("ssd_logical_entries", "ssd_physical_entries", "prefix_ssd_loads", "prefix_ssd_read_bytes",
              "prefix_ssd_payload_bytes", "prefix_h2d_bytes")


def methods(model, cpu_gb, *, oreo_prefix=None, with_hcache=False, extra_oreo_layer_serial=False):
    yield "re-prefill", ["--mode", "active-reprefill"]
    yield "impress", ["--mode", "impress", "--impress-read-percent", "60", "--cpu-prefix-pool-gb", str(cpu_gb)]
    yield "attentionstore", ["--mode", "attentionstore", "--cpu-prefix-pool-gb", str(cpu_gb)]
    if with_hcache:
        yield "hcache", ["--mode", "hcache", "--cpu-prefix-pool-gb", str(cpu_gb)]
    oreo_point = (model, oreo_prefix)
    if model != "30b" and oreo_point != ("13b", 13000):
        yield "oreo-jenga2", ["--mode", "minikv-full_reconstruct", "--full-reconstruct-layout",
                              "v1cache-jenga2", "--reuse-next-reconstructed"]
    extra_serial = extra_oreo_layer_serial and oreo_point in (("7b", 15000), ("13b", 10000))
    if model == "30b" or oreo_point in (("13b", 12000), ("13b", 13000)) or extra_serial:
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
            "--maf-mapping", "top-n", "--num-adapters", str(args.num_adapters), "--prefix-len", str(prefix),
            "--request-rate", str(rate), "--duration", str(duration), "--seed", "42", "--data-seed", "42",
            "--output", str(path)]


def replay_command(args, gpu, model, prefix, rate, duration, pool, trace, name, options):
    # The existing re-prefill baseline reserves extra VRAM for the long-prefix FFN.
    # All methods on a model retain the same prefill scheduling limit.
    slots = {"7b": 120000, "13b": 62000}.get(model, pool) if name == "re-prefill" else pool
    port, nccl_port, internal_port = 19880 + gpu, 39880 + gpu, 49880 + 8 * gpu
    timeout = "86400"
    if getattr(args, "reprefill_30b_short", False):
        port, nccl_port, internal_port = 19891, 39891, 49904
        timeout = "1800"
    host_limit = []
    if getattr(args, "dummy_lora_host_gib", None) is not None:
        host_limit = ["--dummy-lora-host-gib", str(args.dummy_lora_host_gib)]
    return [sys.executable, "-u", "benchmarks/lowra_saturation_exp.py", *options,
            "--model-dir", str(args.data_root / f"Llama-{model}"), "--dummy-adapters", *host_limit,
            "--adapter-base", f"dummy-lora-{model}-rank-{args.lora_rank}", "--num-adapters", str(args.num_adapters),
            "--prefix-len", str(prefix), "--num-token", str(slots), "--batch-max-tokens", str(pool),
            "--scheduler", "online", "--workload-trace", str(trace), "--adapter-profile", "maf",
            "--maf-mapping", "top-n", "--data-seed", "42", "--seeds", "42", "--model-seed", "42",
            "--generation-mode", "trace", "--request-rates", str(rate), "--duration", str(duration),
            "--warmup", "0", "--steady-end", str(duration), "--preflight-requests", "2", "--send-full-prompt",
            "--startup-timeout", "3600", "--request-timeout", timeout, "--drain-timeout", timeout,
            "--port", str(port), "--nccl-port", str(nccl_port), "--internal-port-start", str(internal_port)]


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


async def prepare_trace(args, model, prefix, rate, duration, env, *, existing_only=False):
    directory = args.trace_dir / model / f"p{prefix}_r{rate}_t{duration}"
    path = directory / "trace.json"
    if existing_only:
        if not args.dry_run and not path.is_file():
            raise FileNotFoundError(f"Missing frozen workload trace: {path}")
        return path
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
        adapter_profile="maf", maf_mapping="top-n", data_seed=42, num_adapters=args.num_adapters,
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
        fields = FIELDS + SSD_FIELDS if any("ssd_logical_entries" in row for row in rows) else FIELDS
        writer = csv.DictWriter(output, fieldnames=fields)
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
    row = dict(gpu=gpu, model=model, prefix_tokens=prefix, method=name, rate_req_s=rate, send_s=duration,
                completed_requests=result["completed_requests"], req_s=result["completed_req_per_s_total"],
                output_tok_s=result["output_tokens_per_s_total"], ttft_mean_ms=1000 * result["ttft_mean"],
                ttft_p95_ms=1000 * result["ttft_p95"], tpot_mean_ms=result["tpot_mean_ms"],
                tpot_request_count=result["tpot_request_count"], pool_tokens=config["num_token"],
                host_kv_physical_entries=stats.get("host_prefix_entries"), trace_sha256=digest, point_file=str(path))
    if config.get("prefix_ssd_dir"):
        for key in SSD_FIELDS:
            row[key] = stats[key]
    return row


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
    oreo_only = args.oreo_7b13b or args.paired_oreo
    paired_baselines = args.paired_baselines_7b13b is not None
    frozen_only = (args.paired_reprefill or args.paired_oreo or args.hcache_only is not None
                   or paired_baselines)
    paired_workload = args.ssd_baselines is not None or frozen_only
    points = LONG_PREFIX_POINTS if args.long_prefixes else POINTS
    if args.reprefill_30b_short:
        points = SHORT_30B_REPREFILL
    elif (args.paired_oreo or args.hcache_only is not None or paired_baselines) and not args.long_prefixes:
        points = {model: cases + LONG_PREFIX_POINTS.get(model, ()) for model, cases in POINTS.items()}
    if args.oreo_adapter_count is not None or paired_baselines:
        points = {model: tuple(case for case in points[model] if case[0] >= 3000) for model in ("7b", "13b")}
    selected_models = tuple(points) if paired_workload else queues[gpu]
    if args.prefix_len is not None:
        points = {model: tuple(case for case in points[model] if case[0] == args.prefix_len)
                  for model in selected_models}
        selected_models = tuple(model for model in selected_models if points[model])
        if not selected_models:
            raise ValueError(f"No configured point for --prefix-len {args.prefix_len}")
    for model in selected_models:
        pool = pool_tokens(model)
        for prefix, rate, duration in points[model]:
            if paired_workload:
                rate, duration = 3, 60
            trace = await prepare_trace(args, model, prefix, rate, duration, env, existing_only=frozen_only)
            digest = "" if args.dry_run else trace_digest(args, trace, model, prefix, rate, duration)
            if args.prepare_only:
                continue
            if paired_baselines:
                ssd = ["--prefix-ssd-dir", str(args.spill_dir)]
                suite = [("re-prefill", ["--mode", "active-reprefill"]),
                         ("attentionstore", ["--mode", "attentionstore", *ssd]),
                         ("hcache", ["--mode", "hcache", *ssd, "--hcache-share-ssd"])]
                if args.baseline_method is not None:
                    suite = [(name, options) for name, options in suite if name == args.baseline_method]
            elif args.hcache_only is not None:
                suite = [("hcache", ["--mode", "hcache", "--prefix-ssd-dir", str(args.spill_dir),
                                     "--hcache-share-ssd"])]
            elif args.ssd_baselines is not None:
                ssd = ["--prefix-ssd-dir", str(args.spill_dir)]
                suite = [("attentionstore", ["--mode", "attentionstore", *ssd]),
                         ("impress", ["--mode", "impress", "--impress-read-percent", "60", *ssd])]
                if args.with_hcache:
                    suite.append(("hcache", ["--mode", "hcache", *ssd]))
            else:
                suite = methods(model, args.cpu_prefix_pool_gb, oreo_prefix=prefix if args.paired_oreo else None,
                                with_hcache=args.with_hcache, extra_oreo_layer_serial=args.extra_oreo_layer_serial)
            for name, options in suite:
                if (args.paired_reprefill or args.reprefill_30b_short) and name != "re-prefill":
                    continue
                if oreo_only and not name.startswith("oreo-"):
                    continue
                if name.startswith("oreo-") and (oreo_only or args.lora_rank != 64):
                    options = [*options, "--reconstruction-kernel", "bounded",
                               "--reconstruction-rank", str(args.lora_rank)]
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
    parser.add_argument("--lora-rank", type=int, choices=PAGED_RECONSTRUCTION_RANKS,
                        help="Rank of all adapters (default 32 for --hcache-only, 64 otherwise).")
    parser.add_argument("--num-adapters", type=int,
                        help="Number of adapters in the selected traces (default 128).")
    parser.add_argument("--prefix-len", type=int,
                        help="Run only configured points with this many prefix tokens.")
    add_dummy_lora_host_argument(parser)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--oreo-7b13b", action="store_true",
                        help="Run bounded Oreo only: 7B on GPU 0 and 13B on GPU 1.")
    suites.add_argument("--ssd-baselines", metavar="SSD_DIR", type=Path,
                        help="Run AttentionStore and Impress sequentially on GPU 0 for all 15 points at "
                             "3 req/s for 60 seconds. Overflow prefixes share one file in SSD_DIR.")
    suites.add_argument("--paired-reprefill", action="store_true",
                        help="Run only Re-prefill on GPU 1 using the 15 frozen AttentionStore/Impress "
                             "traces at 3 req/s for 60 seconds.")
    suites.add_argument("--reprefill-30b-short", action="store_true",
                        help="Run Re-prefill on GPU 1 at 2K, 3K, 4K, 5K with 2 req/s for 10 s per point.")
    suites.add_argument("--paired-oreo", action="store_true",
                        help="Run bounded Oreo on GPU 0 using the 19 frozen AttentionStore/Impress "
                             "traces at 3 req/s for 60 seconds.")
    suites.add_argument("--oreo-adapter-count", metavar="N", type=int,
                        help="Run paired Oreo with N adapters on 7B and 13B at 3K and longer, "
                             "including the extra layer-serial points. Use --trace-dir for that count.")
    suites.add_argument("--paired-baselines-7b13b", metavar="SSD_DIR", type=Path,
                        help="Replay Re-prefill, AttentionStore and HCache on GPU 0 for 7B and 13B "
                             "at 3K and longer, using the selected frozen 3 req/s, 60-second traces.")
    suites.add_argument("--hcache-only", metavar="SSD_DIR", type=Path,
                        help="Run only HCache on GPU 0 using the 19 frozen AttentionStore/Impress traces "
                             "at 3 req/s for 60 seconds, sharing one physical SSD prefix per case.")
    parser.add_argument("--baseline-method", choices=("re-prefill", "attentionstore", "hcache"),
                        help="Run only the selected method in --paired-baselines-7b13b.")
    parser.add_argument("--long-prefixes", action="store_true",
                        help="Select 7B 12K/15K and 13B 12K/13K in a paired suite.")
    parser.add_argument("--extra-oreo-layer-serial", action="store_true",
                        help="With --paired-oreo, also run layer_serial_bingxing for the selected 7B 15K and 13B 10K points.")
    parser.add_argument("--with-hcache", action="store_true",
                        help="Include whole-layer hidden-state restoration alongside the DRAM or SSD baselines.")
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
    if args.lora_rank is None:
        args.lora_rank = 32 if args.hcache_only is not None else 64
    if args.oreo_adapter_count is not None:
        if args.num_adapters is not None and args.num_adapters != args.oreo_adapter_count:
            parser.error("--num-adapters must match --oreo-adapter-count")
        args.num_adapters = args.oreo_adapter_count
        args.paired_oreo = args.extra_oreo_layer_serial = True
    if args.num_adapters is None:
        args.num_adapters = 128
    if args.num_adapters <= 0:
        parser.error("the adapter count must be positive")
    if args.dummy_lora_host_gib is not None and args.dummy_lora_host_gib <= 0:
        parser.error("--dummy-lora-host-gib must be positive")
    if args.baseline_method is not None and args.paired_baselines_7b13b is None:
        parser.error("--baseline-method requires --paired-baselines-7b13b")
    if args.extra_oreo_layer_serial and not args.paired_oreo:
        parser.error("--extra-oreo-layer-serial requires --paired-oreo")
    if args.with_hcache and (args.oreo_7b13b or args.paired_reprefill or args.reprefill_30b_short
                             or args.paired_oreo or args.hcache_only is not None
                             or args.paired_baselines_7b13b is not None):
        parser.error("--with-hcache selects the standard comparison or --ssd-baselines")
    args.spill_dir = args.ssd_baselines or args.hcache_only or args.paired_baselines_7b13b
    if args.long_prefixes and args.spill_dir is None and not (args.paired_reprefill or args.paired_oreo):
        parser.error("--long-prefixes requires --ssd-baselines, --paired-reprefill, --paired-oreo or --hcache-only")
    if args.spill_dir is not None:
        if args.gpu == 1 or args.cpu_prefix_pool_gb is not None:
            parser.error("the SSD experiment suites use GPU 0 and their own 400 GiB host budget")
        args.spill_dir = args.spill_dir.resolve()
        args.gpu = 0
    if args.paired_reprefill or args.reprefill_30b_short:
        if args.gpu == 0:
            parser.error("the Re-prefill suites run on GPU 1")
        args.gpu = 1
    if args.paired_oreo:
        if args.oreo_adapter_count is None and args.gpu == 1:
            parser.error("--paired-oreo runs on GPU 0")
        if args.gpu is None:
            args.gpu = 0
    if args.gpu_release_timeout <= 2 or args.gpu_idle_max_mib < 0:
        parser.error("--gpu-release-timeout must exceed the 2-second sample interval "
                     "and --gpu-idle-max-mib must be nonnegative")
    if args.cpu_prefix_pool_gb is None and args.spill_dir is None:
        # Both workers clamp this machine-wide ceiling against live RAM and cgroup
        # limits after loading the model/adapters and again during bank capture.
        physical_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        args.cpu_prefix_pool_gb = (physical_bytes + 10**9 - 1) // 10**9
    elif args.cpu_prefix_pool_gb is not None and args.cpu_prefix_pool_gb < 1:
        parser.error("--cpu-prefix-pool-gb must be at least 1")
    args.output_dir, args.trace_dir, args.data_root = (p.resolve() for p in
                                                      (args.output_dir, args.trace_dir, args.data_root))
    try:
        asyncio.run(main(args))
    except (asyncio.CancelledError, KeyboardInterrupt):
        raise SystemExit(130)
