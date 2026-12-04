"""Complete MiniKV reconstruction with the full-prefix FIFO/LRU cache lifecycle."""

import torch

from slora.common.full_reprefill import FullPrefixKVCache, FullReprefillRuntime
from slora.common.prefix_modes import (
    B_FIRST_LAYOUTS, CPU_FULL_UPLOAD_LAYOUTS, CPU_ZERO, DEFAULT_FULLPREFIX_BUFFER_LAYERS,
    FULLPREFIX_V0, FULL_RECONSTRUCT, PINGPONG_LAYOUTS,
    STREAMED_RECONSTRUCT_LAYOUTS, TOPPINGS, TOPPINGS_JENGA, TOPPINGS_LAYOUTS, TOPPINGS_ONE,
    V1CACHE_JENGA, V1CACHE_JENGA1, V1CACHE_JENGA2, V1CACHE_JENGA_LAYOUTS, resolve_reconstruction_options,
)
from slora.common.lowra_layer_runtime import (
    prepare_reconstruction_metadata, profile_interval, reconstruct_prefix_layer,
)


def create_prefix_store(layout, prefix_len, ranks, pool, staging_rank=None, *,
                        fullprefix_buffer_layers=DEFAULT_FULLPREFIX_BUFFER_LAYERS):
    from slora.common.lowra_static import LowRAStaticPrefixStore

    if layout == FULLPREFIX_V0:
        from slora.common.fullprefix_v0 import FullPrefixV0Store
        return FullPrefixV0Store(prefix_len, ranks, pool, fullprefix_buffer_layers)
    if layout in TOPPINGS_LAYOUTS:
        from slora.common.toppings import ToppingsJengaPrefixStore, ToppingsOnePrefixStore, ToppingsPrefixStore
        stores = {TOPPINGS: ToppingsPrefixStore, TOPPINGS_ONE: ToppingsOnePrefixStore,
                  TOPPINGS_JENGA: ToppingsJengaPrefixStore}
        return stores[layout](prefix_len, ranks, pool)
    if layout in V1CACHE_JENGA_LAYOUTS:
        from slora.common.cpu_baseline import (
            V1cacheJengaPrefixStore, V1cacheJenga1PrefixStore, V1cacheJenga2PrefixStore,
        )
        stores = {V1CACHE_JENGA: V1cacheJengaPrefixStore, V1CACHE_JENGA1: V1cacheJenga1PrefixStore,
                  V1CACHE_JENGA2: V1cacheJenga2PrefixStore}
        return stores[layout](prefix_len, ranks, pool)
    if layout in CPU_FULL_UPLOAD_LAYOUTS:
        from slora.common.cpu_baseline import CpuBaselinePrefixStore, CpuZeroPrefixStore
        store = CpuZeroPrefixStore if layout == CPU_ZERO else CpuBaselinePrefixStore
        return store(prefix_len, ranks, pool)
    args = (prefix_len, list(ranks), ranks, pool.layer_num, pool.head_num, pool.head_num, pool.head_dim)
    options = dict(dtype=pool.dtype, device=pool.device)
    if layout in STREAMED_RECONSTRUCT_LAYOUTS:
        from slora.common.streamed_reconstruct import StreamedPrefixStore
        return StreamedPrefixStore(*args, staging_rank=staging_rank, pingpong=layout in PINGPONG_LAYOUTS,
                                   **options)
    return LowRAStaticPrefixStore(*args, **options)


def create_full_reconstruct_runtime(layout, store, pool, cache, profiler=None, kv_b_first=False, *,
                                    reconstruction_kernel=None, reconstruction_workers=None, reconstruction_rank=None):
    if layout in V1CACHE_JENGA_LAYOUTS:
        from slora.common.cpu_baseline import V1cacheJengaFullReconstructRuntime
        from slora.common.fullprefix_v0 import FullPrefixV0Runtime
        runtime = FullPrefixV0Runtime if layout == FULLPREFIX_V0 else V1cacheJengaFullReconstructRuntime
        return runtime(store, pool, cache, profiler, reconstruction_kernel=reconstruction_kernel,
                       reconstruction_workers=reconstruction_workers, reconstruction_rank=reconstruction_rank)
    resolve_reconstruction_options(FULL_RECONSTRUCT, reconstruction_kernel, reconstruction_workers,
                                   reconstruction_rank, full_reconstruct_layout=layout)
    if layout in TOPPINGS_LAYOUTS:
        from slora.common.toppings import ToppingsFullReconstructRuntime
        return ToppingsFullReconstructRuntime(store, pool, cache, profiler)
    if layout in CPU_FULL_UPLOAD_LAYOUTS:
        from slora.common.cpu_baseline import CpuBaselineFullReconstructRuntime
        return CpuBaselineFullReconstructRuntime(store, pool, cache, profiler)
    if layout in STREAMED_RECONSTRUCT_LAYOUTS:
        from slora.common.streamed_reconstruct import StreamedFullReconstructRuntime
        return StreamedFullReconstructRuntime(store, pool, cache, profiler,
                                             kv_b_first=kv_b_first or layout in B_FIRST_LAYOUTS)
    return FullReconstructRuntime(store, pool, cache, profiler)


class FullReconstructPrefixKVCache(FullPrefixKVCache):
    def reset_access_stats(self):
        super().reset_access_stats()
        self.prefix_reconstruct_builds = 0
        self.prefix_reconstruct_tokens = 0

    def access_stats(self):
        return dict(super().access_stats(),
                    prefix_reconstruct_builds=self.prefix_reconstruct_builds,
                    prefix_reconstruct_tokens=self.prefix_reconstruct_tokens)

    def _validate_prefix_inputs(self, requests):
        # The immutable static store supplies the prefix, not per-request tokens.
        return None

    def _record_prefix_builds(self, misses):
        self.prefix_reconstruct_builds += len(misses)
        self.prefix_reconstruct_tokens += len(misses) * self.prefix_len
        for directory in misses:
            self.prefix_build_counts[directory] = self.prefix_build_counts.get(directory, 0) + 1


class FullReconstructRuntime(FullReprefillRuntime):
    def __init__(self, static_store, mem_manager, cache, profiler=None):
        if static_store.prefix_len != cache.prefix_len:
            raise ValueError("static and reconstructed prefix lengths must match")
        if cache.mem_manager is not mem_manager:
            raise ValueError("full reconstruction must use the cache's Unified Paging pool")
        super().__init__(static_store.prefix_len, mem_manager, cache, profiler)
        self.static_store = static_store
        self.mode = FULL_RECONSTRUCT

    @torch.no_grad()
    def acquire_many(self, requests, infer_adapter):
        def build_prefixes(lora_dirs, prefix_ids, prefix_indices):
            prefix_locs = torch.stack([prefix_indices[directory] for directory in lora_dirs])
            metadata = prepare_reconstruction_metadata(
                self.static_store, lora_dirs, infer_adapter, prefix_locs)
            for layer_id in range(self.static_store.layer_num):
                with profile_interval(self.profiler, "reconstruct", layer_id):
                    reconstruct_prefix_layer(
                        self.static_store, infer_adapter, metadata, layer_id,
                        self.mem_manager.key_buffer[layer_id],
                        self.mem_manager.value_buffer[layer_id])

        return self.cache.acquire_many(requests, build_prefixes)
