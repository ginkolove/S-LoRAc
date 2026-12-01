"""Measure physical H2D overlap with Oreo's prefix kernels in a single streamed replay."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
import json
from math import inf
from pathlib import Path
import sqlite3

from overlap_analysis import intersection_duration, merge_intervals


def range_at(ranges, timestamp):
    i = bisect_right(ranges, (timestamp, inf)) - 1
    return ranges[i] if i >= 0 and timestamp < ranges[i][1] else None


def metrics(copies, kernels, layer_windows):
    # Wall time on the GPU, with concurrent intervals counted once.
    spans = merge_intervals((start, end) for start, end, _ in copies)
    dma = sum(end - start for start, end in spans)
    covered = intersection_duration(spans, kernels)
    in_window = intersection_duration(spans, layer_windows)
    size = sum(size for _, _, size in copies)
    return dict(copies=len(copies), bytes=size, mean_copy_KiB=size / (1024 * len(copies)) if copies else None,
                h2d_ms=dma / 1e6, covered_ms=covered / 1e6, exposed_ms=(dma - covered) / 1e6,
                covered_pct=100 * covered / dma if dma else None,
                layer_window_covered_ms=in_window / 1e6, layer_window_exposed_ms=(dma - in_window) / 1e6,
                layer_window_covered_pct=100 * in_window / dma if dma else None,
                fully_covered=(covered == dma) if dma else None)


def analyze(db, point):
    layout = point["full_reconstruct_layout"]
    if (layout not in ("streamed", "v1cache-contiguous", "v1cache", "resident-pingpong", "v1cache-pingpong")
            or not point["result"]["valid"]
            or point["reset"]["status"] != "confirmed"):
        raise ValueError("expected a successful, drained streamed replay")
    counters = point["runtime"]
    report = measure_transfers(db, counters, kv_b_first=point.get("streamed_kv_b_first", False))
    if layout.startswith("v1cache"):
        contiguous = counters["v1cache_contiguous_allocations"]
        fragmented = counters["v1cache_fragmented_allocations"]
        total = contiguous + fragmented
        report["adapter_allocations"] = dict(contiguous=contiguous, fragmented=fragmented,
                                            contiguous_pct=100 * contiguous / total if total else None)
    return dict(full_reconstruct_layout=layout, trace_sha256=point["trace_sha256"],
                completed_requests=point["result"]["completed_requests"], **report)


def prefetch_deadlines(scopes, finishes, windows):
    """Pair each build's B/Mini prefetches with the preceding layer on the single compute stream."""
    builds = sorted((start, end, tid) for (tid, kind), spans in scopes.items() if kind == "build"
                    for start, end in spans)
    offset = total = late = 0
    for start, end, tid in builds:
        phases = []
        for kind in ("next_b", "mini"):
            spans = scopes[tid, kind]
            phases.append(spans[bisect_left(spans, (start,)):bisect_left(spans, (end,))])
        b_ranges, mini_ranges = phases
        if len(b_ranges) != len(mini_ranges):
            raise ValueError("unpaired B and MiniKV prefetch ranges in a prefix build")
        for i, (b_range, mini_range) in enumerate(zip(b_ranges, mini_ranges)):
            # A resident adapter can have an empty B range. MiniKV is staged on each transition.
            last = max(finishes.get((tid, "next_b", b_range), 0), finishes[tid, "mini", mini_range])
            late += last > windows[offset + i][1]
        total += len(mini_ranges)
        offset += len(mini_ranges) + 1
    if offset != len(windows):
        raise ValueError("prefetch ranges do not match reconstructed layers")
    return dict(prefetches=total, ready_by_current_rope=total - late, late=late)


def measure_transfers(db, counters, *, kv_b_first):
    # The worker starts collection after preflight and flushes it at drain.
    ranges = list(db.execute("""
        SELECT COALESCE(n.text, s.value), n.globalTid, n.start, n.end
          FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
         WHERE COALESCE(n.text, s.value) LIKE 'oreo/io/%'
         ORDER BY n.start
    """))
    markers = [(name, tid & ~0xffffff, ts) for name, tid, ts, _ in ranges if name.startswith("oreo/io/replay_")]
    if ([name for name, _, _ in markers] != ["oreo/io/replay_start", "oreo/io/replay_end"]
            or markers[0][1] != markers[1][1]):
        raise ValueError("expected one complete capture from replay start through drain")
    pid, begin, finish = markers[0][1], markers[0][2], markers[1][2]
    scopes = defaultdict(list)
    builds = mini_layers = 0
    for label, tid, start, end in ranges:
        if end is not None and (tid & ~0xffffff) == pid and begin <= start < end <= finish:
            name = label.rsplit("/", 1)[1]
            scopes[tid, name].append((start, end))
            builds += name == "build"
            mini_layers += name == "mini"

    weight_parts = ()
    if kv_b_first:
        weight_parts = ("layer0_b", "next_b", "query_weights")
        for name, expected in (("layer0_b", builds), ("next_b", mini_layers)):
            captured = sum(len(intervals) for (_, scope), intervals in scopes.items() if scope == name)
            if captured != expected:
                raise ValueError(f"incomplete {name} capture: expected {expected} ranges, got {captured}")

    launches = list(db.execute("""
        SELECT k.start, k.end, s.value, k.streamId
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
         WHERE k.globalPid = ? AND k.start >= ? AND k.end <= ?
           AND (instr(s.value, '_lowra_reconstruct_kernel') OR instr(s.value, '_rotate_add_base'))
         ORDER BY k.start
    """, (pid, begin, finish)))
    layers = builds + mini_layers  # Layer zero has resident MiniKV, every later layer stages once.
    if len(launches) != 3 * layers or len({op[3] for op in launches}) > 1:
        raise ValueError(f"expected K, V and RoPE on one stream for {layers} layers")
    layer_windows = []
    for k, v, rope in zip(launches[::3], launches[1::3], launches[2::3]):
        if not ("_lowra_reconstruct_kernel" in k[2] and "_lowra_reconstruct_kernel" in v[2]
                and "_rotate_add_base" in rope[2] and k[1] <= v[0] and v[1] <= rope[0]):
            raise ValueError("unexpected prefix kernel order within a layer")
        layer_windows.append((k[0], rope[1]))
    kernels = merge_intervals((op[0], op[1]) for op in launches)

    copies = defaultdict(list)
    critical_finishes, query_rounds = {}, {}
    # NVTX attributes the submitting call. Only CUPTI device timestamps enter the overlap.
    for start, end, size, submit, tid in db.execute("""
        SELECT m.start, m.end, m.bytes, r.start, r.globalTid
          FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.correlationId = m.correlationId AND (r.globalTid & ~0xffffff) = m.globalPid
         WHERE m.copyKind = 1 AND m.globalPid = ? AND r.start >= ? AND r.start < ?
    """, (pid, begin, finish)):
        for kind in ("mini", "mini_restore", "lora"):
            scope = range_at(scopes[tid, kind], submit)
            if scope is not None:
                batch = "prefix_build" if range_at(scopes[tid, "build"], submit) else "prefix_hits_only"
                row = (start, end, size)
                copies[batch, kind].append(row)
                if kind == "mini_restore":
                    # A restore is MiniKV traffic, but has no next-layer deadline.
                    copies[batch, "mini"].append(row)
                elif kv_b_first and kind == "mini":
                    key = (tid, kind, scope)
                    critical_finishes[key] = max(end, critical_finishes.get(key, 0))
                elif kv_b_first:
                    part = "query_weights"
                    for name in ("layer0_b", "next_b"):
                        weight_range = range_at(scopes[tid, name], submit)
                        if weight_range is not None:
                            part = name
                            if name == "next_b":
                                key = (tid, name, weight_range)
                                critical_finishes[key] = max(end, critical_finishes.get(key, 0))
                            break
                    copies[batch, part].append(row)
                    if batch == "prefix_build" and part == "query_weights":
                        first, last = query_rounds.get((tid, scope), (start, end))
                        query_rounds[tid, scope] = min(first, start), max(last, end)
                break

    report = {}
    for batch in ("prefix_build", "prefix_hits_only", "all"):
        groups = {}
        restore_parts = ("mini_restore",) if "streamed_mini_restore_h2d_bytes" in counters else ()
        for kind in ("mini", "lora", *restore_parts, *weight_parts):
            rows = (copies["prefix_build", kind] + copies["prefix_hits_only", kind]
                    if batch == "all" else copies[batch, kind])
            groups[kind] = rows
        report[batch] = {kind: metrics(rows, kernels, layer_windows) for kind, rows in
                         (*groups.items(), ("combined", groups["mini"] + groups["lora"]))}
    for kind, counter in (("mini", "streamed_mini_h2d_bytes"), ("lora", "streamed_weight_h2d_bytes")):
        captured, expected = report["all"][kind]["bytes"], counters[counter]
        if captured != expected:
            raise ValueError(f"{kind} captured {captured} bytes, drained worker reports {expected}")
    if "streamed_mini_restore_h2d_bytes" in counters:
        if report["all"]["mini_restore"]["bytes"] != counters["streamed_mini_restore_h2d_bytes"]:
            raise ValueError("captured layer-0 restore bytes differ from the drained worker")
    extra = {}
    if kv_b_first:
        extra["next_layer_inputs"] = prefetch_deadlines(scopes, critical_finishes, layer_windows)
        elapsed_ns = sum(end - start for start, end in query_rounds.values())
        weights = report["prefix_build"]["query_weights"]
        cold = counters.get("streamed_build_cold_uploads")
        extra["remaining_weight_rounds"] = dict(
            rounds=len(query_rounds), elapsed_ms=elapsed_ns / 1e6, cold_adapter_uploads=cold,
            copies_per_cold_adapter=weights["copies"] / cold if cold else None,
            effective_GB_per_s=weights["bytes"] / elapsed_ns if elapsed_ns else None)
    return dict(prefix_build_batches=builds, prefix_reconstruct_kernels=len(launches),
                prefix_kernel_union_ms=sum(end - start for start, end in kernels) / 1e6,
                layer_windows=layers, overlap=report, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("point", type=Path)
    parser.add_argument("--reference", type=Path, help="check the request trace against an unprofiled replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Nsight SQLite export is missing")
    point = json.loads(args.point.read_text())
    if args.reference and point["trace_sha256"] != json.loads(args.reference.read_text())["trace_sha256"]:
        parser.error("the profiled and unprofiled request traces differ")
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        report = analyze(db, point)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for batch, groups in report["overlap"].items():
        for kind, row in groups.items():
            if row["copies"]:
                print(f"{batch:17} {kind:13} {row['copies']:8} copies, {row['mean_copy_KiB']:.1f} KiB/copy, "
                      f"H2D {row['h2d_ms']:.3f} ms, K-to-RoPE coverage {row['layer_window_covered_pct']:.2f}%")
    for key in ("adapter_allocations", "next_layer_inputs", "remaining_weight_rounds"):
        if key in report:
            print(key, report[key])
    print(args.output)


if __name__ == "__main__":
    main()
