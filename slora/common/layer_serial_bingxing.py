"""Stream cold MiniKV and LoRA into their active-adapter pages during layer-serial forward."""

from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from slora.common.lowra_layer_runtime import (
    LowRALayerFrame, LowRALayerRuntime, paged_bounded_options, profile_interval, reconstruct_prefix_layer,
)
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import LAYER_SERIAL_BINGXING, resolve_reconstruction_options
from slora.common.streamed_reconstruct import LayerPrefetchMixin, _WeightQueue, _pending_uploads, _prefill_blocks, _trace_io


class _LayerReady(NamedTuple):
    key: torch.cuda.Event
    value: torch.cuda.Event
    qkv: torch.cuda.Event
    output: torch.cuda.Event


class LayerSerialBingxingRuntime(LayerPrefetchMixin, LowRALayerRuntime):
    supported_modes = (LAYER_SERIAL_BINGXING,)
    serial_kernel = "paged_k_rope"

    def __init__(self, store, pool, profiler=None, workspace_lora_limit=None, *,
                 reconstruction_kernel=None, reconstruction_workers=None, reconstruction_rank=None):
        kernel, self.reconstruction_rank = resolve_reconstruction_options(
            LAYER_SERIAL_BINGXING, reconstruction_kernel, reconstruction_workers, reconstruction_rank)
        super().__init__(store, pool, LAYER_SERIAL_BINGXING, profiler, workspace_lora_limit,
                         reconstruction_kernel=kernel, reconstruction_workers=reconstruction_workers)
        self.copy_stream = torch.cuda.Stream(device=pool.device)
        self.reset_transfer_stats()

    def reset_transfer_stats(self):
        self._toggle_io_capture()
        self.mini_h2d_bytes = self.weight_h2d_bytes = self.cold_uploads = 0
        self.last_reconstruction_kernel = self.last_reconstruction_workers = None
        self.last_reconstruction_profile = None

    def transfer_stats(self):
        return dict(layer_serial_bingxing_mini_h2d_bytes=self.mini_h2d_bytes,
                    layer_serial_bingxing_weight_h2d_bytes=self.weight_h2d_bytes,
                    layer_serial_bingxing_cold_uploads=self.cold_uploads)

    def prepare_prefill_weights(self, directories, infer_adapter):
        # The standalone startup profiler runs attention without a prefix. Its
        # weight-only upload must leave the joint MiniKV/LoRA cold marker intact.
        uploads = _pending_uploads(directories, infer_adapter)
        blocks = _prefill_blocks(self.mem_manager, self.static_store.layer_num, uploads, set())
        self.weight_h2d_bytes += _WeightQueue(blocks).copy()

    def _make_frame(self, unique, infer_adapter, metadata, prefix_locs, request_ids):
        return LayerSerialBingxingFrame(self, infer_adapter, metadata, prefix_locs, unique, request_ids)


class LayerSerialBingxingFrame(LowRALayerFrame):
    def __init__(self, runtime, infer_adapter, metadata, prefix_locs, unique, request_ids):
        super().__init__(runtime, infer_adapter, metadata, prefix_locs, len(unique), request_ids)
        pages = [infer_adapter.mini_pages[d] for d in unique]
        self.mini_slot_ids = pages[0].unsqueeze(0) if len(pages) == 1 else pad_sequence(pages, batch_first=True)
        self.directories = unique
        self.paged_options = {}
        self.uploads = _pending_uploads(unique, infer_adapter)
        self.fully_queued = False
        if self.uploads:
            self.runs = {d: contiguous_slot_runs(infer_adapter.mini_pages[d]) for d in self.uploads}
            if not runtime.events:
                runtime.events = [_LayerReady(*(torch.cuda.Event() for _ in range(4)))
                                  for _ in range(runtime.static_store.layer_num)]
            # Pool allocation and page-table updates were submitted on compute.
            # From here the copy stream writes distinct final destinations at every layer.
            compute = torch.cuda.current_stream(runtime.copy_stream.device)
            runtime.copy_stream.wait_stream(compute)
            try:
                with torch.cuda.stream(runtime.copy_stream):
                    self._stage_pair(0, 0)
            except Exception:
                compute.wait_stream(runtime.copy_stream)
                raise

    def set_bounded_workers(self, workers):
        self.paged_options = paged_bounded_options(self.runtime, self.directories, self.runtime.prefetch_workers,
                                                  default_workers=workers)
        self.prefetch_workers = self.runtime.last_reconstruction_workers

    @_trace_io("mini")
    def _copy_mini(self, layer, side):
        runtime = self.runtime
        for directory, runs in self.runs.items():
            runtime.mini_h2d_bytes += runtime.static_store.upload_mini_layers(
                directory, runs, runtime.mem_manager, (layer,), sides=(side,))

    def _stage_pair(self, layer, side):
        runtime = self.runtime
        name = "host_prefetch_v" if side else "host_prefetch_k"
        with profile_interval(runtime.profiler, name, layer, runtime.copy_stream):
            self._copy_mini(layer, side)
            runtime._copy_required_b(self.uploads.values(), layer, side, side + 1)
            ready = runtime.events[layer]
            (ready.value if side else ready.key).record(runtime.copy_stream)

    def _query_blocks(self, layer, components):
        # Physical weight rows are K,V,Q,O. K/V B already occupy their final pages.
        for upload in self.uploads.values():
            for side, begin, end in components:
                yield from upload.blocks(self.runtime.mem_manager, layer, side,
                                         begin * upload.rank, end * upload.rank)

    def _stage_query(self, layer):
        runtime = self.runtime
        ready = runtime.events[layer]
        for name, components, event in (
            ("host_prefetch_qkv", ((0, 0, 3), (1, 2, 3)), ready.qkv),
            ("host_prefetch_o", ((0, 3, 4), (1, 3, 4)), ready.output),
        ):
            with profile_interval(runtime.profiler, name, layer, runtime.copy_stream):
                runtime.weight_h2d_bytes += _WeightQueue(self._query_blocks(layer, components)).copy()
                event.record(runtime.copy_stream)
        if layer + 1 == runtime.static_store.layer_num:
            self.fully_queued = True

    def _before_value(self, layer):
        if layer == 0:
            # Launch K before spending host time submitting the first V copies.
            with torch.cuda.stream(self.runtime.copy_stream):
                self._stage_pair(0, 1)
        self.runtime.events[layer].value.wait()

    def before_layer(self, layer_id):
        runtime = self.runtime
        if self.uploads:
            runtime.events[layer_id].key.wait()
        with profile_interval(runtime.profiler, "reconstruct", layer_id):
            reconstruct_prefix_layer(runtime.static_store, self.infer_adapter, self.metadata, layer_id,
                                     *self.buffers(layer_id), mini_slot_ids=self.mini_slot_ids,
                                     prepare_v=self._before_value if self.uploads else None, fuse_paged_k_rope=True,
                                     **self.paged_options)
        if self.uploads:
            with torch.cuda.stream(runtime.copy_stream):
                if layer_id == 0:
                    self._stage_query(0)
                following = layer_id + 1
                if following < runtime.static_store.layer_num:
                    self._stage_pair(following, 0)
                    self._stage_pair(following, 1)
                    self._stage_query(following)

    def before_qkv(self, layer_id):
        if self.uploads:
            self.runtime.events[layer_id].qkv.wait()

    def after_attention(self, layer_id):
        if self.uploads:
            self.runtime.events[layer_id].output.wait()

    def finish(self):
        if not self.finished and self.uploads:
            # Join even on partial submission, before either pool owner can reuse
            # these addresses. An incomplete upload remains pending for a retry.
            torch.cuda.current_stream(self.runtime.copy_stream.device).wait_stream(self.runtime.copy_stream)
            if self.fully_queued:
                for directory in self.uploads:
                    del self.infer_adapter.pending_weights[directory]
                self.runtime.cold_uploads += len(self.uploads)
        super().finish()
