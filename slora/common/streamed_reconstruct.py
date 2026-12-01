"""Full prefix reconstruction from first-layer GPU and later host MiniKV."""

from dataclasses import replace
from functools import wraps
import os

import torch

from slora.common.full_reconstruct import FullReconstructRuntime
from slora.common.lowra_layer_runtime import prepare_reconstruction_metadata, profile_interval, reconstruct_prefix_layer
from slora.common.lowra_static import LowRAStaticPrefixStore
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import PACKED_V1CACHE_LAYOUTS


_PROFILE_IO = os.environ.get("SLORA_STREAMED_IO_NVTX") == "1"


def _trace_io(name):
    """Annotate submitting CPU calls for the opt-in Nsight Systems replay."""
    def decorate(function):
        if not _PROFILE_IO:
            return function

        @wraps(function)
        def traced(*args, **kwargs):
            torch.cuda.nvtx.range_push("oreo/io/" + name)
            try:
                return function(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
        return traced
    return decorate


def streamed_layout_budget(prefix_len, ranks, config, total_slots, *, pingpong=False):
    """Return staging rank capacity and the total GPU charge in all-layer KV slots (TP=1 MHA)."""
    layers, width = config["num_hidden_layers"], config["hidden_size"]
    ranks = sorted(ranks, reverse=True)
    slot_width = layers * width
    if pingpong:
        bank_rank = sum(ranks)
        mini_elements = min(2, layers) * prefix_len * bank_rank
        return bank_rank, prefix_len + (mini_elements + slot_width - 1) // slot_width
    # Each simultaneous miss needs its own complete prefix in addition to the shared BaseKV.
    max_misses = max(0, total_slots // prefix_len - 1)
    staging_rank = sum(ranks[:max_misses]) if layers > 1 else 0
    gpu_rank = sum(ranks) + min(2, layers - 1) * staging_rank
    return staging_rank, prefix_len + (prefix_len * gpu_rank + slot_width - 1) // slot_width


class StreamedPrefixStore(LowRAStaticPrefixStore):
    def __init__(self, *args, staging_rank, pingpong=False, **kwargs):
        super().__init__(*args, resident_mini_layers=0 if pingpong else 1, **kwargs)
        self.pingpong = pingpong
        self.first_host_layer = 0 if pingpong else 1
        sample = self.base_k[0]
        # Each adapter/layer can send both K and V with one contiguous DMA.
        self.host_mini = {d: torch.zeros((self.layer_num - self.first_host_layer, 2, self.prefix_len, r),
                                         dtype=sample.dtype, device="cpu", pin_memory=sample.is_cuda)
                          for d, r in self.lora_ranks.items()}
        self.staging_rank = self.total_rank if pingpong else staging_rank
        self.stages = [sample.new_empty((self.prefix_len, 2 * self.staging_rank))
                       for _ in range(min(2, self.layer_num - self.first_host_layer))]
        if pingpong:
            self.restore_layer_zero(self.lora_dirs)

    def _copy_layer(self, layer, stage, directories, offsets):
        length = self.prefix_len
        copied_rank = 0
        for directory, start in zip(directories, offsets):
            rank = self.lora_ranks[directory]
            host = self.host_mini[directory][layer - self.first_host_layer]
            stage.view(-1).narrow(0, 2 * start * length, 2 * rank * length).copy_(
                host.view(-1), non_blocking=True)
            copied_rank += rank
        return 2 * length * copied_rank * stage.element_size()

    @_trace_io("mini")
    def stage_layer(self, layer, stage, directories, offsets):
        return self._copy_layer(layer, stage, directories, offsets)

    @_trace_io("mini_restore")
    def restore_layer_zero(self, directories):
        offsets = [self.get_lora_rank_range_by_dir(d)[0] for d in directories]
        return self._copy_layer(0, self.stages[0], directories, offsets)


class _AdapterUpload:
    """Direct pinned-host DMA into physical runs of the adapter's final paging slots."""
    def __init__(self, adapter, locations, kvqo=False):
        self.adapter = adapter
        self.rank = adapter.r
        self.kvqo = kvqo
        self.runs = contiguous_slot_runs(locations)

    def blocks(self, pool, layer, side, begin, end):
        host = self.adapter.layers[layer].w_combined_home[side]
        target = (pool.key_buffer if side == 0 else pool.value_buffer)[layer]
        for logical, physical, size in self.runs:
            first, stop = max(logical, begin), min(logical + size, end)
            if first < stop:
                offset = physical + first - logical
                yield target.narrow(0, offset, stop - first), host[first:stop]


def _pending_uploads(directories, infer_adapter):
    pending = infer_adapter.pending_weights
    kvqo = getattr(infer_adapter, "layout", "streamed") in PACKED_V1CACHE_LAYOUTS
    return {d: _AdapterUpload(*pending[d], kvqo=kvqo) for d in directories if d in pending}


def _prefill_blocks(pool, layers, uploads, misses):
    # Earlier query layers have the earliest deadlines. Misses' K/V B rows
    # are already copied by the critical path and remain in their final slots.
    for layer in range(layers):
        yield from _prefill_layer_blocks(pool, layer, uploads, misses)


def _prefill_layer_blocks(pool, layer, uploads, misses):
    for directory, upload in uploads.items():
        r = upload.rank
        yield from upload.blocks(pool, layer, 0, 0, 4 * r)
        if directory not in misses:
            yield from upload.blocks(pool, layer, 1, 0, 4 * r)
        elif upload.kvqo:
            yield from upload.blocks(pool, layer, 1, 2 * r, 4 * r)
        else:
            yield from upload.blocks(pool, layer, 1, 0, r)
            yield from upload.blocks(pool, layer, 1, 3 * r, 4 * r)


class _WeightQueue:
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.block = next(self.blocks, None)

    @_trace_io("lora")
    def copy(self, budget=None):
        copied = 0
        while self.block is not None:
            target, host = self.block
            row_bytes = host.stride(0) * host.element_size()
            rows = len(host) if budget is None else min(len(host), (budget - copied) // row_bytes)
            if rows == 0:
                break
            if rows == len(host):
                target.copy_(host, non_blocking=True)
                self.block = next(self.blocks, None)
            else:
                target[:rows].copy_(host[:rows], non_blocking=True)
                self.block = target[rows:], host[rows:]
            copied += rows * row_bytes
        return copied


def upload_full_weights(directories, infer_adapter):
    """Copy pending adapters directly from host to their final Q/K/V/O slots."""
    pool = infer_adapter.mem_manager
    uploads = _pending_uploads(directories, infer_adapter)
    if not uploads:
        return 0
    copied = _WeightQueue(_prefill_blocks(pool, pool.layer_num, uploads, set())).copy()
    for directory in uploads:
        del infer_adapter.pending_weights[directory]
    return copied


class LayerPrefetchMixin:
    def _toggle_io_capture(self):
        # The benchmark resets before replay and after drain. Flush CUPTI in the
        # worker before its normal shutdown can discard the last activity buffer.
        active = getattr(self, "_capture_active", None)
        if active is not None:
            torch.cuda.synchronize(self.copy_stream.device)
            if active:
                torch.cuda.nvtx.mark("oreo/io/replay_end")
                torch.cuda.cudart().cudaProfilerStop()
            else:
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.mark("oreo/io/replay_start")
            self._capture_active = not active
        elif _PROFILE_IO:
            self._capture_active = False

    @_trace_io("lora")
    def _copy_required_b(self, uploads, layer, first_projection=0, stop_projection=2):
        """Copy a range of reconstruction B projections in K, V order."""
        copied = 0
        for upload in uploads:
            offset = 0 if upload.kvqo else 1
            begin = (offset + first_projection) * upload.rank
            end = (offset + stop_projection) * upload.rank
            for target, host in upload.blocks(self.mem_manager, layer, 1, begin, end):
                target.copy_(host, non_blocking=True)
                copied += host.numel() * host.element_size()
        self.weight_h2d_bytes += copied
        return copied

    def _reconstruct_prefetched(self, directories, metadata, infer_adapter, uploads,
                                copy_mini, mini_inputs, restore_zero=None):
        """Copy critical inputs on a side stream, then spend the window on query weights.

        Static ping-pong banks supply a resident first layer and a restore callback.
        Pool-backed MiniKV uploads layer zero too and keeps each layer in its own pool bank.
        """
        static, pool = self.static_store, self.mem_manager
        layers = static.layer_num
        misses = set(directories)
        required = [uploads[d] for d in directories if d in uploads]
        compute = torch.cuda.current_stream(static.base_k[0].device)
        copy = self.copy_stream
        inputs_ready, window_start, weights_ready = (torch.cuda.Event() for _ in range(3))
        copy_next_b = _trace_io("next_b")(self._copy_required_b)
        with torch.cuda.stream(copy):
            _trace_io("layer0_b")(self._copy_required_b)(required, 0)
            if restore_zero is None:
                self.mini_h2d_bytes += copy_mini(0)
            inputs_ready.record(copy)

        def copy_remaining(layer):
            blocks = _prefill_layer_blocks(pool, layer, uploads, misses)
            self.weight_h2d_bytes += _WeightQueue(blocks).copy()

        def prefetch(next_layer):
            # Called just after K is submitted. At the start of this window
            # the previous reader of the destination bank has finished.
            with torch.cuda.stream(copy):
                copy.wait_event(window_start)
                if next_layer == layers:
                    copy_remaining(0)
                    weights_ready.record(copy)
                    if restore_zero is not None and layers > 2 and layers % 2 == 0:
                        restore_zero()
                    return
                with profile_interval(self.profiler, "host_prefetch", next_layer, copy):
                    copy_next_b(required, next_layer)
                    self.mini_h2d_bytes += copy_mini(next_layer)
                inputs_ready.record(copy)

        for layer in range(layers):
            compute.wait_event(inputs_ready)
            window_start.record(compute)
            with profile_interval(self.profiler, "reconstruct", layer):
                reconstruct_prefix_layer(static, infer_adapter, metadata, layer,
                                         pool.key_buffer[layer], pool.value_buffer[layer],
                                         prefetch_next=prefetch, **mini_inputs(layer))
            if layer + 1 < layers:
                # The next reconstruction waits on its inputs, independently
                # of these weights. Submit V and RoPE before issuing more DMA.
                with torch.cuda.stream(copy):
                    copy_remaining(layer + 1)

        if restore_zero is not None and layers > 2 and layers % 2:
            # An odd layer count finishes in bank A; wait for its final reader.
            copy.wait_stream(compute)
            with torch.cuda.stream(copy):
                restore_zero()
        return weights_ready


class StreamedFullReconstructRuntime(LayerPrefetchMixin, FullReconstructRuntime):
    def __init__(self, static_store, mem_manager, cache, profiler=None, *, kv_b_first=False):
        super().__init__(static_store, mem_manager, cache, profiler)
        self.kv_b_first = kv_b_first or static_store.pingpong
        self.copy_stream = torch.cuda.Stream(device=static_store.base_k[0].device)
        self.reset_transfer_stats()

    def reset_transfer_stats(self):
        self._toggle_io_capture()
        self.mini_h2d_bytes = 0
        self.mini_restore_h2d_bytes = 0
        self.weight_h2d_bytes = 0
        self.build_cold_uploads = 0
        self.window_bytes_per_prefix = None
        self.sample = None

    def _weight_budget(self, count, critical_bytes, initial_budget):
        # Observe a previous overlapped layer without synchronizing the host.
        if self.sample is not None:
            compute, copy, n, size = self.sample
            if compute[1].query() and copy[1].query():
                copy_ms = copy[0].elapsed_time(copy[1])
                if copy_ms > 0:
                    self.window_bytes_per_prefix = size * compute[0].elapsed_time(compute[1]) / (copy_ms * n)
                self.sample = None
        if self.window_bytes_per_prefix is None:
            return initial_budget
        return max(0, int(self.window_bytes_per_prefix * count) - critical_bytes)

    def _restore_layer_zero(self, directories):
        restored = self.static_store.restore_layer_zero(directories)
        self.mini_h2d_bytes += restored
        self.mini_restore_h2d_bytes += restored

    def _build_pingpong(self, directories, metadata, infer_adapter, uploads):
        static = self.static_store
        offsets = [static.get_lora_rank_range_by_dir(d)[0] for d in directories]

        def copy_mini(layer):
            return static.stage_layer(layer, static.stages[layer % 2], directories, offsets)

        return self._reconstruct_prefetched(
            directories, metadata, infer_adapter, uploads, copy_mini,
            lambda layer: {"staged_mini": static.stages[layer % 2]},
            restore_zero=lambda: self._restore_layer_zero(directories))

    @_trace_io("build")
    def _build(self, directories, indices, infer_adapter, uploads):
        static, pool = self.static_store, self.mem_manager
        locations = torch.stack([indices[d] for d in directories])
        metadata = prepare_reconstruction_metadata(static, directories, infer_adapter, locations)
        if static.pingpong:
            return self._build_pingpong(directories, metadata, infer_adapter, uploads)
        offsets, rank_sum = [], 0
        for directory in directories:
            offsets.append(rank_sum)
            rank_sum += static.lora_ranks[directory]
        if static.stages and rank_sum > static.staging_rank:
            raise RuntimeError("admitted MiniKV misses exceed streamed staging capacity")
        compact = replace(metadata, rank_starts=metadata.rank_starts.new_tensor(offsets))
        mini_bytes = 2 * static.prefix_len * rank_sum * static.mini_k[0].element_size()
        required = [uploads[d] for d in directories if d in uploads]
        misses = set(directories)
        remaining = _WeightQueue(_prefill_blocks(pool, static.layer_num, uploads, misses))
        row_bytes = pool.key_buffer[0][0].numel() * pool.key_buffer[0].element_size()
        # Start the B-first schedule with just the required transfers until a
        # completed window gives us a spare-bandwidth estimate for query weights.
        initial_budget = 0 if self.kv_b_first else sum(
            (6 if d in misses else 8) * u.rank * row_bytes for d, u in uploads.items())

        compute = torch.cuda.current_stream(locations.device)
        copy = self.copy_stream
        ready = torch.cuda.Event()
        window_start = torch.cuda.Event() if self.kv_b_first and static.stages else None
        consumed = [] if self.kv_b_first else [torch.cuda.Event() for _ in static.stages]
        copy_first_b = copy_next_b = self._copy_required_b
        if self.kv_b_first and _PROFILE_IO:
            copy_first_b = _trace_io("layer0_b")(copy_first_b)
            copy_next_b = _trace_io("next_b")(copy_next_b)
        with torch.cuda.stream(copy):
            # All layers have the same packed K/V-B dimensions for each miss.
            critical_bytes = mini_bytes + copy_first_b(required, 0)
            ready.record(copy)

        first_sample = 0 if self.kv_b_first else 1
        sample_layer = min(first_sample, static.layer_num - 2) if self.sample is None else -1
        if sample_layer >= 0:
            comp_times = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            copy_times = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

        def stage_inputs(layer):
            slot = (layer - 1) % len(static.stages)
            with torch.cuda.stream(copy):
                if window_start is not None:
                    # All earlier layers have finished with this ping-pong slot
                    # by the time the current compute window opens.
                    copy.wait_event(window_start)
                elif layer > len(static.stages):
                    copy.wait_event(consumed[slot])
                if sample_layer == layer - 1:
                    copy_times[0].record(copy)
                with profile_interval(self.profiler, "host_prefetch", layer, copy):
                    if self.kv_b_first:
                        copy_next_b(required, layer)
                    static.stage_layer(layer, static.stages[slot], directories, offsets)
                    self.mini_h2d_bytes += mini_bytes
                    if not self.kv_b_first:
                        copy_next_b(required, layer)
                ready.record(copy)
                if sample_layer == layer - 1:
                    copy_times[1].record(copy)
                    self.sample = comp_times, copy_times, len(directories), critical_bytes

        for layer in range(static.layer_num):
            slot = (layer - 1) % len(static.stages) if layer else None
            if layer and not self.kv_b_first:
                stage_inputs(layer)

            # Bind this wait to the current ready record before prefetch reuses
            # the event for the following layer. Optional uploads follow that record.
            compute.wait_event(ready)
            prefetch_next = None
            if window_start is not None and layer + 1 < static.layer_num:
                window_start.record(compute)
                prefetch_next = stage_inputs
            if layer == sample_layer:
                comp_times[0].record(compute)
            with profile_interval(self.profiler, "reconstruct", layer):
                reconstruct_prefix_layer(static, infer_adapter, metadata if layer == 0 else compact, layer,
                                         pool.key_buffer[layer], pool.value_buffer[layer],
                                         staged_mini=None if layer == 0 else static.stages[slot],
                                         prefetch_next=prefetch_next)
            if layer == sample_layer:
                comp_times[1].record(compute)
            if layer and consumed:
                consumed[slot].record(compute)

            with torch.cuda.stream(copy):
                if layer + 1 == static.layer_num:
                    self.weight_h2d_bytes += remaining.copy()
                elif self.kv_b_first or layer:
                    budget = self._weight_budget(len(directories), critical_bytes, initial_budget)
                    self.weight_h2d_bytes += remaining.copy(budget)

    @torch.no_grad()
    def prepare_prefill_weights(self, directories, infer_adapter):
        """Queue complete cold weights on the query stream when there is no prefix build."""
        self.weight_h2d_bytes += upload_full_weights(directories, infer_adapter)

    @torch.no_grad()
    def acquire_many(self, requests, infer_adapter):
        directories = dict.fromkeys(req["adapter_dir"] for req in requests)

        def build(misses, prefix_ids, indices):
            uploads = _pending_uploads(directories, infer_adapter)
            static = self.static_store
            compute = torch.cuda.current_stream(static.base_k[0].device)
            self.copy_stream.wait_stream(compute)
            weights_ready = None
            try:
                weights_ready = self._build(misses, indices, infer_adapter, uploads)
            except Exception:
                if static.pingpong and static.layer_num > 2:
                    # A partially submitted build may already have overwritten A.
                    # Restore it before a retry can reuse any of these prefixes.
                    self.copy_stream.wait_stream(compute)
                    with torch.cuda.stream(self.copy_stream):
                        self._restore_layer_zero(misses)
                raise
            finally:
                if weights_ready is None:
                    compute.wait_stream(self.copy_stream)
                else:
                    # Only the next cold build needs A's restore, which is already
                    # ordered ahead of its layer-0 B copies on the same copy stream.
                    compute.wait_event(weights_ready)
            self.build_cold_uploads += len(uploads)
            for directory in uploads:
                del infer_adapter.pending_weights[directory]

        if all(d in self.cache.entries for d in directories):
            self.prepare_prefill_weights(directories, infer_adapter)
        return self.cache.acquire_many(requests, build)
