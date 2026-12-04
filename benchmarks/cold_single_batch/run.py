"""Measure HTTP TTFT and full completion for one batch of prefix misses under four input layouts."""

import argparse
import asyncio
import csv
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
from statistics import mean, median
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import uuid

import aiohttp


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import lowra_saturation_exp as replay
from benchmarks import run_main_experiment as main_exp
from slora.common.prefix_modes import FULL_RECONSTRUCT, PAGED_WORKERS_PER_SM, V1CACHE_JENGA2, mini_kv_slots


BATCH_SIZE = 4
REPETITIONS = 3
RANK = 64
METHODS = ("cpu-baseline", "toppings-jenga", "v1cache-jenga2", "cached")
KEYS = ("mean_request_ttft_ms", "batch_last_first_token_ms",
        "admission_to_last_first_token_ms", "batch_completion_s", "batch_output_tok_s")


def read_json(path):
    return json.loads(path.read_text())


def free_ports():
    with socket.socket() as http, socket.socket() as nccl:
        for item in (http, nccl):
            item.bind(("127.0.0.1", 0))
        return http.getsockname()[1], nccl.getsockname()[1]


def select_batch(args):
    trace, digest = replay.load_trace(args.workload_trace)
    assert digest == args.workload_sha256
    requests = replay.bind_requests(trace, replay.adapter_dirs_for_run(args))
    selected = {}
    for request in requests:
        selected.setdefault(request["adapter_dir"], request)
        if len(selected) == BATCH_SIZE:
            break
    assert len(selected) == BATCH_SIZE
    return list(selected.values())


async def prepare_cached_inputs(server):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True), trust_env=False) as session:
        async with session.post(server + "/benchmark/prepare_cached_inputs",
                                params={"operation_id": str(uuid.uuid4())},
                                timeout=aiohttp.ClientTimeout(total=120)) as response:
            result = await response.json()
            if response.status != 200 or not result.get("ok"):
                raise RuntimeError(f"Cached preload failed: {result}")
            return result["stats"]


async def run_round(session, server, process, directory, args, selected, label, method, shape):
    requests = [dict(row, req_id=f"{label}-{row['req_id']}", req_time=0.0) for row in selected]
    event_check = [replay.MeanTPOT() for _ in requests]
    preload = await prepare_cached_inputs(server) if method == "cached" else None
    origin = time.monotonic()
    responses = await asyncio.gather(*[
        replay.send_request(session, server, req, args, origin, tpot=check)
        for req, check in zip(requests, event_check)
    ])
    if not all(response.success and check.requests == 1 for response, check in zip(responses, event_check)):
        replay.write_json(directory / f"{label}-failed.json", [asdict(row) for row in responses])
        raise RuntimeError("Failed request or coalesced first SSE event")
    reset = await replay.reset_runtime(server, str(uuid.uuid4()), process)
    stats = reset["stats"]["per_rank"][0]
    access = stats["prefix_access_before"]
    assert access["batch_unique_misses"] == access["prefix_reconstruct_builds"] == BATCH_SIZE
    assert access["batch_unique_hits"] == 0
    assert not stats["prefix_cache_after"]["cached_lora_dirs"]
    method_key = method.replace("-", "_")
    weight_key, mini_key = f"{method_key}_weight_h2d_bytes", f"{method_key}_mini_h2d_bytes"
    layers, hidden = shape["num_hidden_layers"], shape["hidden_size"]
    weight_bytes = BATCH_SIZE * 8 * hidden * RANK * layers * 2
    mini_bytes = BATCH_SIZE * 2 * args.prefix_len * RANK * layers * 2
    assert stats[weight_key] == weight_bytes and stats[mini_key] == mini_bytes
    timed_weights = stats[weight_key]
    timed_mini = stats[mini_key]
    if preload is not None:
        assert preload["ready_monotonic"] < origin and preload["host_samples_match"]
        assert preload["full_prefix_entries"] == 0 and preload["adapter_dirs"] == [r["adapter_dir"] for r in requests]
        assert preload["weight_slots"] == BATCH_SIZE * 4 * RANK
        assert preload["mini_slots"] == BATCH_SIZE * mini_kv_slots(args.prefix_len, RANK, hidden)
        assert preload[weight_key] == weight_bytes and preload[mini_key] == mini_bytes
        assert stats["cached_reconstruction_kernel"] == "bounded"
        k_per_sm, v_per_sm = PAGED_WORKERS_PER_SM[RANK]
        sm_count = preload["device_sm_count"]
        assert stats["cached_reconstruction_profile"] == dict(rank=RANK, k_workers=k_per_sm * sm_count,
                                                               v_workers=v_per_sm * sm_count)
        timed_weights -= preload[weight_key]
        timed_mini -= preload[mini_key]
        assert timed_weights == timed_mini == 0
    cycles = list(map(json.loads, (directory / "runtime.cycles.jsonl").read_text().splitlines()))
    ids = {req["req_id"] for req in requests}
    matching = [cycle for cycle in cycles if ids.intersection(cycle["completed_request_ids"])]
    assert len(matching) == 1
    cycle = matching[0]
    assert cycle["valid"] and cycle["admissions"] == 1 and set(cycle["completed_request_ids"]) == ids
    assert cycle["completed_requests"] == cycle["admitted_requests"] == BATCH_SIZE
    assert cycle["aborted_requests"] == 0 and cycle["waiting_min"] == 0
    output_tokens = sum(row.output_tokens for row in responses)
    assert cycle["generated_tokens"] == output_tokens == sum(row["output_len"] for row in requests)
    arrival = min(row.start_time for row in responses)
    all_first = max(row.first_token_time for row in responses)
    completion = max(row.end_time for row in responses) - arrival
    metrics = dict(
        mean_request_ttft_ms=1000 * mean(row.first_token_time - row.start_time for row in responses),
        batch_last_first_token_ms=1000 * (all_first - arrival),
        admission_to_last_first_token_ms=1000 * ((origin - cycle["start"]) + all_first),
        client_start_spread_ms=1000 * (max(row.start_time for row in responses) - arrival),
        batch_completion_s=completion, batch_output_tok_s=output_tokens / completion,
    )
    replay.atomic_json(directory / f"{label}.json", dict(
        label=label, client_monotonic_origin=origin, requests=[asdict(row) for row in responses],
        metrics=metrics, service_cycle=cycle, reset=reset, input_preload=preload,
        timed_mini_h2d_bytes=timed_mini, timed_weight_h2d_bytes=timed_weights))
    print(f"  {label}   mean request TTFT {metrics['mean_request_ttft_ms']:.1f} ms   "
          f"batch complete {completion:.3f} s", flush=True)
    return metrics


def case_arguments(options, prefix, method, pool, dest):
    layout = V1CACHE_JENGA2 if method == "cached" else method
    flags = ["--mode", FULL_RECONSTRUCT, "--full-reconstruct-layout", layout, "--reuse-next-reconstructed"]
    if layout == V1CACHE_JENGA2:
        flags.extend(["--reconstruction-kernel", "bounded", "--reconstruction-rank", str(RANK)])
    # The trace supplies the request data. The four clients below submit together.
    trace = main_exp.TRACE_ROOT / options.model / f"p{prefix}_r3_t60" / "trace.json"
    settings = SimpleNamespace(data_root=options.data_root, lora_rank=RANK)
    invocation = main_exp.replay_command(settings, options.gpu, options.model, prefix, 3, 60,
                                         pool, trace, method, flags)
    args = replay.parse_args([*invocation[3:], "--output-dir", str(dest)])
    args.request_timeout = 180
    return args


def server_command(args, method, directory):
    command = replay.server_command(args, directory / "runtime.jsonl")
    assert command[2:4] == ["-m", "slora.server.api_server"]
    entrypoint = "serve_cached" if method == "cached" else "serve_batch"
    command[3] = f"benchmarks.cold_single_batch.{entrypoint}"
    return command


async def run_case(options, prefix, method, pool, shape, gpu_uuid):
    dest = options.output_dir / f"p{prefix}" / method
    args = case_arguments(options, prefix, method, pool, dest)
    selected = select_batch(args)
    output_tokens = sum(row["output_len"] for row in selected)
    if options.dry_run:
        command = server_command(args, method, dest)
        print(f"GPU {options.gpu}  {options.model}  prefix={prefix}  {method}  "
              f"kernel={args.reconstruction_kernel}  pool={pool}  batch={len(selected)}  "
              f"output_tokens={output_tokens}  server={command[3].rsplit('.', 1)[-1]}")
        return
    identity = dict(model=options.model, prefix_tokens=prefix, method=method, rank=RANK,
                    batch_size=BATCH_SIZE, repetitions=REPETITIONS, output_tokens=output_tokens,
                    pool_tokens=pool, gpu_uuid=gpu_uuid, trace_sha256=args.workload_sha256)
    summary = dest / "summary.json"
    if summary.is_file():
        old = read_json(summary)
        if any(old.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Existing result has a different configuration: {summary}")
        print(f"Already measured: {summary}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=dest, prefix="run-"))
    idle = await replay.wait_for_gpu_release(gpu_uuid, 300, 512)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES=gpu_uuid, PYTHONPATH=str(ROOT), PYTHONHASHSEED="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SLORA_STREAMED_IO_NVTX="0")
    if method == "cached":
        env["SLORA_CACHED_BATCH_ADAPTERS"] = json.dumps([r["adapter_dir"] for r in selected])
    args.port, args.nccl_port = free_ports()
    command = server_command(args, method, directory)
    server = f"http://127.0.0.1:{args.port}"
    replay.write_json(directory / "inputs.json", dict(
        **identity, workload_trace=str(args.workload_trace), gpu_release_check=idle,
        command=command, requests=selected, python_hash_seed=0))
    print(f"{options.model}  prefix={prefix}  {method}  {directory}", flush=True)
    with (directory / "server.log").open("w") as server_log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=server_log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), trust_env=False) as session:
                await replay.wait_ready(session, server, process, 900)
                initial = await replay.reset_runtime(server, str(uuid.uuid4()), process)
                replay.write_json(directory / "initial_reset.json", initial)
                await run_round(session, server, process, directory, args, selected, "warmup", method, shape)
                trials = []
                for number in range(1, REPETITIONS + 1):
                    trials.append(await run_round(session, server, process, directory, args, selected,
                                                  f"trial-{number:02d}", method, shape))
        finally:
            replay.stop_server(process)
    replay.atomic_json(summary, dict(**identity, **{key: median(row[key] for row in trials) for key in KEYS},
                                     raw_dir=str(directory.relative_to(options.output_dir))))


def write_summary(directory):
    rows = [read_json(path) for path in directory.glob("p*/*/summary.json")]
    rows.sort(key=lambda row: (row["prefix_tokens"], METHODS.index(row["method"])))
    summary = directory / "summary.csv"
    temporary = summary.with_name(f".summary-{uuid.uuid4().hex}.csv")
    with temporary.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if summary.exists():
        temporary.chmod(summary.stat().st_mode & 0o777)
    temporary.replace(summary)


async def main(options):
    task = asyncio.current_task()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, task.cancel)
    pool = main_exp.pool_tokens(options.model)
    shape = read_json(options.data_root / f"Llama-{options.model}" / "config.json")
    if options.dry_run:
        for prefix in options.prefixes:
            for method in options.methods:
                await run_case(options, prefix, method, pool, shape, None)
        return

    options.output_dir.mkdir(parents=True, exist_ok=True)
    with (options.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(options.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        for prefix in options.prefixes:
            for method in options.methods:
                await run_case(options, prefix, method, pool, shape, gpu_uuid)
                write_summary(options.output_dir)
    print(options.output_dir / "summary.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("7b", "13b"), default="7b")
    parser.add_argument("--prefixes", nargs="+", type=int, default=(7000, 10000, 12000))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate traces and print cases without starting a server")
    options = parser.parse_args()
    options.data_root = Path("/data/hub").resolve()
    options.output_dir = (options.output_dir or ROOT / "benchmarks/results" /
                          f"single_batch_{options.model}_r{RANK}").resolve()
    asyncio.run(main(options))
