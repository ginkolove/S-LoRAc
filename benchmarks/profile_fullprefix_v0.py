"""Compare cold Jenga2 and host-BaseKV restores on one GPU, including physical K/V overlap."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slora.common.full_reconstruct import FullReconstructPrefixKVCache, create_full_reconstruct_runtime, create_prefix_store
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import (
    FULLPREFIX_V0, FULL_RECONSTRUCT, PAGED_RECONSTRUCTION_RANKS, V1CACHE_JENGA2, mini_kv_slots,
)
from slora.server.router.model_infer.infer_adapter import create_paged_infer_adapter


def physical_overlap(path, layers, side_bytes, v_input_bytes):
    events = json.loads(path.read_text())["traceEvents"]
    kernels = sorted((e["ts"], e["dur"]) for e in events if e.get("cat") == "kernel"
                     and "_bounded_paged_projection" in e["name"])
    transfers = sorted((e["ts"], e["dur"], e["args"]["bytes"], e["args"]["stream"])
                       for e in events if e.get("cat") == "gpu_memcpy" and "HtoD" in e["name"])
    copies = [t for t in transfers if t[2] == side_bytes]
    if len(kernels) != 2 * layers or len(copies) != 2 * layers:
        raise ValueError(f"{path}: expected {2*layers} ordered K/V kernels and BaseKV copies, "
                         f"got {len(kernels)} kernels and {len(copies)} copies")

    def overlap(a, b):
        return max(0, min(a[0] + a[1], b[0] + b[1]) - max(a[0], b[0]))

    k, v_dma = kernels[::2], copies[1::2]
    # Each side starts with the shared Base DMA, followed by exactly the cold
    # adapters' Mini and required B bytes. Exclude metadata and the query-weight tail.
    stream = [t for t in transfers if t[3] == copies[0][3]]
    starts = [i for i, t in enumerate(stream) if t[2] == side_bytes]
    if len(starts) != len(copies):
        raise ValueError("BaseKV copies used more than one stream")
    v_inputs = []
    for start in starts[1::2]:
        end, payload = start, 0
        while end < len(stream) and payload < v_input_bytes:
            payload += stream[end][2]
            end += 1
        group = stream[start:end]
        if payload != v_input_bytes or any(t[2] == side_bytes for t in group[1:]):
            raise ValueError("V inputs do not match the expected BaseV, MiniV and B_V bytes")
        v_inputs.append(group)
    return dict(k_kernel_median_ms=median(d for _, d in k) / 1000,
                base_v_dma_median_ms=median(t[1] for t in v_dma) / 1000,
                same_layer_k_covers_base_v_pct=100 * sum(overlap(a, b) for a, b in zip(k, v_dma))
                                               / sum(t[1] for t in v_dma),
                all_v_inputs_span_median_ms=median(g[-1][0] + g[-1][1] - g[0][0] for g in v_inputs) / 1000,
                same_layer_k_covers_all_v_dma_pct=100 * sum(overlap(a, t) for a, group in zip(k, v_inputs) for t in group)
                                                  / sum(t[1] for group in v_inputs for t in group),
                base_dma_overlapped_by_any_reconstruct_pct=100 * sum(overlap(a, b) for a in kernels for b in copies)
                                                          / sum(t[1] for t in copies))


def run_case(args, config, misses, depth):
    layers, width = config["num_hidden_layers"], config["hidden_size"]
    heads, prefix, rank = config["num_attention_heads"], args.prefix_len, args.rank
    layout = FULLPREFIX_V0 if depth else V1CACHE_JENGA2
    ranks = {str(i): rank for i in range(misses)}
    # Fixed cold work, enough physical pages for weights, final output and temporary MiniKV.
    slots = misses * (4 * rank + prefix + mini_kv_slots(prefix, rank, width)) + (0 if depth else prefix)
    pool = MemoryAllocator(slots, slots, torch.float16, heads, width // heads, layers)
    store = create_prefix_store(layout, prefix, ranks, pool, fullprefix_buffer_layers=depth or 1)
    torch.manual_seed(42)
    # Use identical, nonzero FP16 sources across depths, outside the timed region.
    scratch = torch.empty((prefix, heads, width // heads), device="cuda", dtype=pool.dtype)
    for layer in range(layers):
        for dest in (store.base_k[layer], store.base_v[layer]):
            dest.copy_(scratch.normal_(std=0.02))
    del scratch
    angles = torch.randn(prefix, pool.head_dim // 2, device="cuda")
    store.bind_key_rope(angles.cos().half(), angles.sin().half())
    adapters = []
    for name in ranks:
        store.host_mini[name].uniform_(-0.05, 0.05)
        weights = torch.empty((layers, 2, 4 * rank, heads, pool.head_dim), dtype=pool.dtype,
                              pin_memory=True).uniform_(-0.05, 0.05)
        adapters.append(SimpleNamespace(lora_dir=name, r=rank, scaling=0.5,
                                        layers=[SimpleNamespace(w_combined_home=w) for w in weights]))
    infer = create_paged_infer_adapter(pool, None, FULL_RECONSTRUCT, layout, prefix)
    cache = FullReconstructPrefixKVCache(prefix, pool)
    runtime = create_full_reconstruct_runtime(layout, store, pool, cache, reconstruction_rank=rank)
    requests = [dict(adapter_dir=d, input_id=[1]) for d in ranks]
    side_bytes = prefix * width * 2

    def cold_restore():
        infer.load_adapters(adapters)
        torch.cuda.synchronize()
        runtime.reset_transfer_stats()
        start = perf_counter()
        runtime.acquire_many(requests, infer)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        if depth and runtime.base_h2d_bytes != 2 * layers * side_bytes:
            raise AssertionError("expected one shared BaseKV transfer per cold batch")
        if runtime.mini_h2d_bytes != 4 * layers * misses * prefix * rank:
            raise AssertionError("unexpected cold MiniKV transfer volume")
        cache.release_many(ranks.keys())
        cache.evict_many(ranks.keys())
        infer.offload_adapters([])
        if pool.can_use_mem_size + pool.base_prefix_slots != slots:
            raise AssertionError("cold restore leaked pool pages")
        return elapsed

    for _ in range(args.warmup):
        cold_restore()
    elapsed = [cold_restore() for _ in range(args.iterations)]
    result = dict(layout=layout, buffer_layers=depth, misses=misses, rank=rank, prefix_len=prefix,
                  layers=layers, hidden_size=width, gpu=torch.cuda.get_device_name(), restore_ms=elapsed,
                  restore_median_ms=median(elapsed), counters=runtime.transfer_stats())
    if depth:
        # Collect CUPTI separately so tracing overhead is absent from the latency samples.
        trace = args.output_dir / f"miss{misses}-depth{depth}.trace.json"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profiler:
            cold_restore()
        profiler.export_chrome_trace(str(trace))
        result.update(physical_overlap(trace, layers, side_bytes, side_bytes + 2 * misses * rank * (prefix + width)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prefix-len", required=True, type=int)
    parser.add_argument("--rank", type=int, choices=PAGED_RECONSTRUCTION_RANKS, default=64)
    parser.add_argument("--misses", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--depths", type=int, nargs="+", choices=(0, 1, 2, 3), default=[0, 1, 2, 3],
                        help="0 is the GPU-resident Jenga2 reference.")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=9)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if min(args.misses) < 1 or min(args.prefix_len, args.iterations, args.warmup) < 1:
        parser.error("prefix length, misses, warmup and iterations must be positive")
    config = json.loads((args.model_dir / "config.json").read_text())
    if config.get("num_key_value_heads", config["num_attention_heads"]) != config["num_attention_heads"]:
        parser.error("the packed Jenga2 kernel requires MHA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for misses in args.misses:
        for depth in args.depths:
            result = run_case(args, config, misses, depth)
            path = args.output_dir / f"miss{misses}-depth{depth}.json"
            path.write_text(json.dumps(result, indent=2) + "\n")
            print(f"{path}: median cold restore {result['restore_median_ms']:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
