"""Replay ten requests at one-second intervals for each 30B Jenga2 prefix on GPU 0."""

import argparse
import asyncio
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
SOURCE = RESULTS / "main_maf_top128_traces/30b/p5000_r2_t10/trace.json"
DEFAULT_PREFIX_LENGTHS = (1000, 2000, 3000, 4000, 5000)
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-token", type=int, default=11000, help="Total unified pool slots for every prefix")
    parser.add_argument("--prefix-lens", type=int, nargs="+", choices=sorted((*DEFAULT_PREFIX_LENGTHS, 1500, 2500)),
                        default=DEFAULT_PREFIX_LENGTHS,
                        help="Shared prefix lengths to replay, in the given order")
    options = parser.parse_args()
    if len(set(options.prefix_lens)) != len(options.prefix_lens):
        parser.error("--prefix-lens must contain distinct lengths")

    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu_uuid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      SLORA_STREAMED_IO_NVTX="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2")
    from benchmarks import lowra_saturation_exp as bench
    from benchmarks.lmsys_maf_trace import load_trace

    base, _ = load_trace(SOURCE)
    requests = [dict(request, req_time=float(second))
                for second, request in enumerate(base["requests"][:10])]
    if len(requests) != 10:
        raise ValueError(f"Expected at least ten requests in {SOURCE}")
    max_private = max(len(request["input_ids"]) + request["output_len"] for request in requests)

    root = Path(mkdtemp(prefix="llama30b_jenga2_gpu0_1rps_10s_", dir=RESULTS))
    print(f"Results: {root}", flush=True)
    for prefix in options.prefix_lens:
        output = root / f"p{prefix}"
        output.mkdir()
        trace_path = output / "workload.json"
        config = dict(base["config"], prefix_len=prefix, max_context_len=prefix + max_private,
                      request_rate=1, duration=10, arrival_distribution="fixed_interval")
        bench.write_json(trace_path, dict(schema=base["schema"], config=config, maf=base["maf"],
                                         requests=requests, source_trace=str(SOURCE)))
        args = bench.parse_args([
            "--mode", "minikv-full_reconstruct", "--full-reconstruct-layout", "v1cache-jenga2",
            "--reconstruction-rank", "64", "--reuse-next-reconstructed",
            "--model-dir", config["tokenizer"], "--dummy-adapters",
            "--adapter-base", "dummy-lora-30b-rank-64", "--num-adapters", "128",
            "--prefix-len", str(prefix), "--num-token", str(options.num_token), "--scheduler", "online",
            "--workload-trace", str(trace_path), "--adapter-profile", "maf", "--maf-mapping", "top-n",
            "--request-rates", "1", "--duration", "10", "--warmup", "0", "--steady-end", "10",
            "--seeds", "42", "--model-seed", "42", "--generation-mode", "trace",
            "--preflight-requests", "2", "--send-full-prompt",
            "--startup-timeout", "3600", "--request-timeout", "1800", "--drain-timeout", "1800",
            "--port", "19930", "--nccl-port", "39930", "--internal-port-start", "49930",
            "--output-dir", str(output),
        ])
        # The generic frozen-trace reader labels MAF arrivals as Poisson by default.
        args.workload_kind = "lmsys_maf_fixed_interval"
        print(f"GPU 0, prefix {prefix}, pool {args.num_token}", flush=True)
        asyncio.run(bench.main(args))


if __name__ == "__main__":
    main()
