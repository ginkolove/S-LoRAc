"""Full reconstruction with CPU-resident source tensors and temporary unified-pool MiniKV."""

import ctypes
from functools import lru_cache

import torch
from torch.nn.utils.rnn import pad_sequence

from slora.common.full_reconstruct import FullReconstructRuntime
from slora.common.lowra_layer_runtime import (
    paged_bounded_options, prepare_reconstruction_metadata, profile_interval, reconstruct_prefix_layer,
)
from slora.common.lowra_static import LowRAStaticPrefixStore
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import (
    CPU_BASELINE, CPU_ZERO, DYNAMIC_BASE_LAYOUTS, FULL_RECONSTRUCT, TOKEN_ROW_MINI_LAYOUTS,
    V1CACHE_JENGA, V1CACHE_JENGA1, V1CACHE_JENGA2, mini_kv_slots, resolve_reconstruction_options,
)
from slora.common.streamed_reconstruct import (
    LayerPrefetchMixin, _WeightQueue, _pending_uploads, _prefill_blocks, _trace_io, upload_full_weights,
)


class CpuBaselinePrefixStore(LowRAStaticPrefixStore):
    layout = CPU_BASELINE
    first_host_layer = 0

    def __init__(self, prefix_len, ranks, pool, *, base_buffers=None):
        self.mini_slot_counts = {d: mini_kv_slots(prefix_len, r, pool.cell_size, self.layout)
                                 for d, r in ranks.items()}
        # Allocate host sources before taking permanent ownership of pool slots.
        self.host_mini = {
            directory: torch.zeros((pool.layer_num, 2, prefix_len, rank), dtype=pool.dtype,
                                   device="cpu", pin_memory=pool.key_buffer[0].is_cuda)
            for directory, rank in ranks.items()
        }
        super().__init__(prefix_len, list(ranks), ranks, pool.layer_num, pool.head_num, pool.head_num,
                         pool.head_dim, base_pool=pool, resident_mini_layers=0,
                         dynamic_base=self.layout in DYNAMIC_BASE_LAYOUTS, base_buffers=base_buffers)

    def upload_mini(self, directory, slots, pool):
        return self.upload_mini_layers(directory, contiguous_slot_runs(slots), pool, range(self.layer_num))

    def upload_mini_layers(self, directory, runs, pool, layers, sides=(0, 1)):
        host = self.host_mini[directory]
        width = pool.cell_size
        banks = (pool.key_buffer, pool.value_buffer)
        for logical, physical, length in runs:
            first = logical * width
            elements = min(length * width, self.prefix_len * self.lora_ranks[directory] - first)
            for layer in layers:
                for side in sides:
                    source = host[layer, side].view(-1).narrow(0, first, elements)
                    banks[side][layer].view(-1).narrow(0, physical * width, elements).copy_(
                        source, non_blocking=True)
        return len(layers) * len(sides) * host[0, 0].numel() * host.element_size()


class V1cacheJengaPrefixStore(CpuBaselinePrefixStore):
    layout = V1CACHE_JENGA


class V1cacheJenga1PrefixStore(CpuBaselinePrefixStore):
    layout = V1CACHE_JENGA1


class V1cacheJenga2PrefixStore(CpuBaselinePrefixStore):
    layout = V1CACHE_JENGA2


@lru_cache(maxsize=1)
def _cuda_memcpy_2d_async():
    # Use the CUDA runtime already loaded by PyTorch. A strided Tensor.copy_ from
    # CPU can materialize a second device tensor outside the unified pool.
    copy = ctypes.CDLL(torch._C.__file__).cudaMemcpy2DAsync
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    copy.argtypes = [ptr, size, ptr, size, size, size, ctypes.c_int, ptr]
    copy.restype = ctypes.c_int
    return copy


class CpuZeroPrefixStore(CpuBaselinePrefixStore):
    layout = CPU_ZERO

    def upload_mini(self, directory, slots, pool):
        host = self.host_mini[directory]
        rank = self.lora_ranks[directory]
        row_bytes = rank * host.element_size()
        pitch = pool.cell_size * host.element_size()
        # A contiguous run of token slots is a pitched destination. Copy just
        # the rank columns of each row, leaving the unused columns untouched.
        with torch.cuda.device_of(slots):
            if slots.is_cuda:
                copy_2d = _cuda_memcpy_2d_async()
                stream = torch.cuda.current_stream(slots.device).cuda_stream
            for logical, physical, length in contiguous_slot_runs(slots):
                for layer in range(self.layer_num):
                    for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                        src = host[layer, side, logical:logical + length]
                        dst = bank[layer].narrow(0, physical, length).view(length, pool.cell_size)
                        if slots.is_cuda:
                            # cudaMemcpyHostToDevice = 1. Host sources outlive the entire build.
                            torch.cuda.check_error(copy_2d(
                                dst.data_ptr(), pitch, src.data_ptr(), row_bytes,
                                row_bytes, length, 1, stream))
                        else:
                            dst[:, :rank].copy_(src)
        return host.numel() * host.element_size()


class CpuBaselineFullReconstructRuntime(FullReconstructRuntime):
    def __init__(self, static_store, mem_manager, cache, profiler=None):
        super().__init__(static_store, mem_manager, cache, profiler)
        self.reset_transfer_stats()

    def reset_transfer_stats(self):
        self.mini_h2d_bytes = 0
        self.weight_h2d_bytes = 0
        self.peak_mini_slots = 0

    def transfer_stats(self):
        prefix = self.static_store.layout.replace("-", "_")
        return {f"{prefix}_mini_h2d_bytes": self.mini_h2d_bytes,
                f"{prefix}_weight_h2d_bytes": self.weight_h2d_bytes,
                f"{prefix}_peak_mini_slots": self.peak_mini_slots}

    def prepare_prefill_weights(self, directories, infer_adapter):
        self.weight_h2d_bytes += upload_full_weights(directories, infer_adapter)

    def _upload_inputs(self, directories, misses, pages, infer_adapter):
        for directory, locations in zip(misses, pages):
            self.mini_h2d_bytes += self.static_store.upload_mini(directory, locations, self.mem_manager)
        self.prepare_prefill_weights(directories, infer_adapter)

    def _gpu_layers(self, infer_adapter, metadata, mini_slot_ids, start_layer=0, first_row=0):
        pool = self.mem_manager
        for layer in range(start_layer, self.static_store.layer_num):
            with profile_interval(self.profiler, "reconstruct", layer):
                reconstruct_prefix_layer(self.static_store, infer_adapter, metadata, layer,
                                         pool.key_buffer[layer], pool.value_buffer[layer],
                                         mini_slot_ids=mini_slot_ids, first_row=first_row)
            first_row = 0

    def _upload_and_reconstruct(self, directories, misses, pages, infer_adapter, metadata, mini_slot_ids):
        self._upload_inputs(directories, misses, pages, infer_adapter)
        self._gpu_layers(infer_adapter, metadata, mini_slot_ids)

    @torch.no_grad()
    def acquire_many(self, requests, infer_adapter):
        directories = dict.fromkeys(req["adapter_dir"] for req in requests)
        static, pool = self.static_store, self.mem_manager

        def build(misses, prefix_ids, indices):
            counts = [static.mini_slot_counts[d] for d in misses]
            required = sum(counts)
            # Outputs and weights already own slots. Keep the incoming queries'
            # private KV and one decode slot per request available during a cpu-zero build.
            private = (sum(len(req["input_id"]) + 1 for req in requests)
                       if static.layout in TOKEN_ROW_MINI_LAYOUTS else 0)
            while required + private > pool.can_use_mem_size:
                if not self.cache.evict_one():
                    raise RuntimeError(f"temporary MiniKV needs {required} slots with {private} for private KV, "
                                       f"{pool.can_use_mem_size} free")
            # One allocation reserves every input before the first DMA, even in a fragmented pool.
            slots = pool.alloc(required)
            try:
                self.peak_mini_slots = max(self.peak_mini_slots, slots.numel())
                pages = slots.split(counts)
                mini_slot_ids = (slots.view(len(misses), static.prefix_len) if static.layout in TOKEN_ROW_MINI_LAYOUTS
                                 else pad_sequence(pages, batch_first=True))
                prefix_locs = torch.stack([indices[d] for d in misses])
                metadata = prepare_reconstruction_metadata(static, misses, infer_adapter, prefix_locs)
                self._upload_and_reconstruct(directories, misses, pages, infer_adapter, metadata, mini_slot_ids)
            finally:
                # Hand pages back only after the last reader, also on partial builds.
                if slots.is_cuda:
                    torch.cuda.current_stream(slots.device).synchronize()
                pool.free(slots)

        if all(d in self.cache.entries for d in directories):
            # A prefix may survive eviction of the query adapter's weights.
            self.prepare_prefill_weights(directories, infer_adapter)
        return self.cache.acquire_many(requests, build)


class V1cacheJengaFullReconstructRuntime(LayerPrefetchMixin, CpuBaselineFullReconstructRuntime):
    def __init__(self, static_store, mem_manager, cache, profiler=None, *,
                 reconstruction_kernel=None, reconstruction_workers=None, reconstruction_rank=None):
        self.reconstruction_kernel, self.reconstruction_rank = resolve_reconstruction_options(
            FULL_RECONSTRUCT, reconstruction_kernel, reconstruction_workers, reconstruction_rank,
            full_reconstruct_layout=static_store.layout)
        self.reconstruction_workers = reconstruction_workers
        super().__init__(static_store, mem_manager, cache, profiler)
        self.copy_stream = torch.cuda.Stream(device=mem_manager.key_buffer[0].device)

    def reset_transfer_stats(self):
        self._toggle_io_capture()
        super().reset_transfer_stats()
        self.last_reconstruction_kernel = self.last_reconstruction_workers = self.last_reconstruction_profile = None

    @_trace_io("build")
    def _upload_and_reconstruct(self, directories, misses, pages, infer_adapter, metadata, mini_slot_ids):
        # Resolve fragmented physical runs once, before overlapping the per-layer DMAs.
        runs = [(d, contiguous_slot_runs(ids)) for d, ids in zip(misses, pages)]
        uploads = _pending_uploads(directories, infer_adapter)
        compute = torch.cuda.current_stream(mini_slot_ids.device)
        self.copy_stream.wait_stream(compute)

        @_trace_io("mini")
        def copy_mini(layer, **selection):
            return sum(self.static_store.upload_mini_layers(d, spans, self.mem_manager, (layer,), **selection)
                       for d, spans in runs)

        try:
            if self.static_store.layout == V1CACHE_JENGA:
                self._reconstruct_prefetched(misses, metadata, infer_adapter, uploads, copy_mini,
                                             lambda layer: {"mini_slot_ids": mini_slot_ids})
            else:
                self._reconstruct_inputs_first(misses, metadata, infer_adapter, uploads, copy_mini, mini_slot_ids)
        finally:
            # The pool owner fences compute before freeing slots, including during rollback.
            # Join even a partially submitted copy before handing those slots to another build.
            compute.wait_stream(self.copy_stream)
        for directory in uploads:
            del infer_adapter.pending_weights[directory]

    def _paged_options(self, misses, split_kv):
        if self.reconstruction_kernel == "bounded":
            self.last_reconstruction_kernel = "bounded"
            return paged_bounded_options(self, misses, self.reconstruction_workers)
        if split_kv:
            self.last_reconstruction_kernel = "paged_k_rope"
        return {}

    def _reconstruct_inputs_first(self, misses, metadata, infer_adapter, uploads, copy_mini, mini_slot_ids):
        pool, store = self.mem_manager, self.static_store
        compute = torch.cuda.current_stream(mini_slot_ids.device)
        required = [uploads[d] for d in misses if d in uploads]
        first_b = _trace_io("layer0_b")(self._copy_required_b)
        next_b = _trace_io("next_b")(self._copy_required_b)
        split_kv = store.layout == V1CACHE_JENGA2
        paged_options = self._paged_options(misses, split_kv)
        key_ready = torch.cuda.Event()
        value_ready = torch.cuda.Event() if split_kv else None

        def stage_inputs(layer, side, ready):
            copy_b = first_b if layer == 0 else next_b
            operation = "host_prefetch" if side is None else ("host_prefetch_k", "host_prefetch_v")[side]
            with torch.cuda.stream(self.copy_stream):
                with profile_interval(self.profiler, operation, layer, self.copy_stream):
                    if side is None:
                        copy_b(required, layer)
                        self.mini_h2d_bytes += copy_mini(layer)
                    else:
                        self.mini_h2d_bytes += copy_mini(layer, sides=(side,))
                        copy_b(required, layer, side, side + 1)
                ready.record(self.copy_stream)
            compute.wait_event(ready)

        def prepare_v(layer):
            # K is already queued. Only the V consumer waits for these copies.
            stage_inputs(layer, 1, value_ready)

        for layer in range(store.layer_num):
            stage_inputs(layer, 0 if split_kv else None, key_ready)
            with profile_interval(self.profiler, "reconstruct", layer):
                reconstruct_prefix_layer(store, infer_adapter, metadata, layer,
                                         pool.key_buffer[layer], pool.value_buffer[layer], mini_slot_ids=mini_slot_ids,
                                         prepare_v=prepare_v if split_kv else None, fuse_paged_k_rope=split_kv,
                                         **paged_options)

        self._upload_query_weights(uploads, misses)

    def _upload_query_weights(self, uploads, misses):
        with torch.cuda.stream(self.copy_stream):
            blocks = _prefill_blocks(self.mem_manager, self.static_store.layer_num, uploads, set(misses))
            self.weight_h2d_bytes += _WeightQueue(blocks).copy()
