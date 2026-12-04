"""Jenga2 full reconstruction with one shared host BaseKV and a bounded GPU prefetch window."""

import torch

from slora.common.cpu_baseline import CpuBaselinePrefixStore, V1cacheJengaFullReconstructRuntime
from slora.common.lowra_layer_runtime import profile_interval, reconstruct_prefix_layer
from slora.common.prefix_modes import FULLPREFIX_V0, fullprefix_buffer_slots


class FullPrefixV0Store(CpuBaselinePrefixStore):
    layout = FULLPREFIX_V0

    def __init__(self, prefix_len, ranks, pool, depth):
        self.buffer_slots = fullprefix_buffer_slots(prefix_len, pool.layer_num, depth)
        shape = (2, prefix_len, pool.head_num, pool.head_dim)
        host = torch.zeros((pool.layer_num, *shape), dtype=pool.dtype, device="cpu",
                           pin_memory=pool.key_buffer[0].is_cuda)
        super().__init__(prefix_len, ranks, pool,
                         base_buffers=(list(host[:, 0].unbind()), list(host[:, 1].unbind())))
        self.stages = torch.empty((min(depth, pool.layer_num), *shape), device=pool.device, dtype=pool.dtype)


class FullPrefixV0Runtime(V1cacheJengaFullReconstructRuntime):
    def __init__(self, store, pool, cache, profiler=None, **kernel_options):
        super().__init__(store, pool, cache, profiler, **kernel_options)
        # Independent events let K[i+depth] reuse a bank while V[i] is still running.
        side_count = 2 * len(store.stages)
        self.ready = [torch.cuda.Event() for _ in range(side_count)]
        self.consumed = [torch.cuda.Event() for _ in range(side_count)]

    def reset_transfer_stats(self):
        super().reset_transfer_stats()
        self.base_h2d_bytes = 0

    def transfer_stats(self):
        store = self.static_store
        return dict(super().transfer_stats(), fullprefix_v0_base_h2d_bytes=self.base_h2d_bytes,
                    fullprefix_v0_buffer_layers=len(store.stages), fullprefix_v0_buffer_slots=store.buffer_slots,
                    fullprefix_v0_buffer_bytes=store.stages.numel() * store.stages.element_size())

    def _reconstruct_inputs_first(self, misses, metadata, infer_adapter, uploads, copy_mini, mini_slot_ids):
        store, pool = self.static_store, self.mem_manager
        compute = torch.cuda.current_stream(mini_slot_ids.device)
        required = [uploads[d] for d in misses if d in uploads]
        paged = self._paged_options(misses, split_kv=True)
        window, steps = len(self.ready), 2 * store.layer_num

        def stage(step):
            layer, side = divmod(step, 2)
            slot = step % window
            source = (store.base_k, store.base_v)[side][layer]
            with torch.cuda.stream(self.copy_stream):
                if step >= window:
                    self.copy_stream.wait_event(self.consumed[slot])
                with profile_interval(self.profiler, ("host_prefetch_k", "host_prefetch_v")[side],
                                      layer, self.copy_stream):
                    store.stages[slot // 2, side].copy_(source, non_blocking=True)
                    self.base_h2d_bytes += source.numel() * source.element_size()
                    self.mini_h2d_bytes += copy_mini(layer, sides=(side,))
                    self._copy_required_b(required, layer, side, side + 1)
                self.ready[slot].record(self.copy_stream)

        stage(0)
        for step in range(steps):
            layer, side = divmod(step, 2)
            slot = step % window
            compute.wait_event(self.ready[slot])
            with profile_interval(self.profiler, ("reconstruct_k", "reconstruct_v")[side], layer, compute):
                reconstruct_prefix_layer(store, infer_adapter, metadata, layer, pool.key_buffer[layer],
                                         pool.value_buffer[layer], mini_slot_ids=mini_slot_ids,
                                         staged_base=store.stages[slot // 2], sides=(side,),
                                         fuse_paged_k_rope=True, **paged)
            self.consumed[slot].record(compute)
            if step == 0:
                # Start K[0] before spending host time submitting the rest of the first window.
                for initial in range(1, window):
                    stage(initial)
            if step + window < steps:
                stage(step + window)
        self._upload_query_weights(uploads, misses)
