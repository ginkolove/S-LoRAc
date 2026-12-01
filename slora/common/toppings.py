"""CPU-assisted prefix reconstruction into the final Unified Paging slots."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
import logging
from threading import Event, Lock
from time import perf_counter

import torch

from slora.common.cpu_baseline import CpuBaselineFullReconstructRuntime, CpuBaselinePrefixStore, CpuZeroPrefixStore
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import TOPPINGS, TOPPINGS_JENGA, TOPPINGS_ONE


# Finish or discard at most one block when the GPU input transfer completes.
CPU_BLOCK_ROWS = 64


class _HostKeyRope:
    host_cos = host_sin = None

    def bind_key_rope(self, cos, sin):
        super().bind_key_rope(cos, sin)
        self.host_cos = cos.to(device="cpu", dtype=torch.float32).unsqueeze(1)
        self.host_sin = sin.to(device="cpu", dtype=torch.float32).unsqueeze(1)


class ToppingsPrefixStore(_HostKeyRope, CpuZeroPrefixStore):
    layout = TOPPINGS


class ToppingsJengaPrefixStore(_HostKeyRope, CpuBaselinePrefixStore):
    layout = TOPPINGS_JENGA


class ToppingsOnePrefixStore(ToppingsPrefixStore):
    layout = TOPPINGS_ONE

    def upload_mini(self, directory, slots, pool):
        host = self.host_mini[directory]  # [layer, K/V, token, rank], pinned on CUDA
        rank = host.size(-1)
        try:
            stage = torch.empty_like(host[0], device=slots.device)
        except torch.cuda.OutOfMemoryError:
            # The request already owns its token slots and can still upload into them directly.
            logging.getLogger(__name__).warning("toppings-one staging allocation failed, using direct MiniKV upload")
            return super().upload_mini(directory, slots, pool)

        for layer in range(self.layer_num):
            # The copy and both scatters use the current stream. The next layer can
            # overwrite this buffer as soon as both banks have consumed its contents.
            stage.copy_(host[layer], non_blocking=True)
            for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                rows = bank[layer].view(-1, pool.cell_size)
                rows[:, :rank].index_copy_(0, slots, stage[side])
        return host.numel() * host.element_size()


class _CpuPrefixJob:
    """Publish consecutive finished rows for all misses and copy them into their final slots."""

    def __init__(self, runtime, misses, infer_adapter, metadata):
        self.runtime = runtime
        self.store = runtime.static_store
        self.minis = [self.store.host_mini[d] for d in misses]
        self.adapters = [infer_adapter.host_adapters[d] for d in misses]
        self.scales = metadata.scalings.tolist()
        self.output_runs = [[contiguous_slot_runs(block) for block in row.split(CPU_BLOCK_ROWS)]
                            for row in metadata.prefix_locs.cpu()]
        self.lock = Lock()
        self.stop = Event()
        self.completed_rows = 0  # Across layers, per adapter.
        self.blocks = []

    def handoff(self):
        with self.lock:
            self.stop.set()
            return self.completed_rows

    def _compute_block(self, layer, start, end, weights):
        base_k = self.runtime.host_base_k[layer][start:end]
        base_v = self.runtime.host_base_v[layer][start:end]
        result = torch.empty((len(weights), 2, *base_k.shape), dtype=base_k.dtype,
                             pin_memory=self.runtime.copy_stream is not None)
        for i, (mini, weight, scale) in enumerate(zip(self.minis, weights, self.scales)):
            delta = torch.bmm(mini[layer, :, start:end].float(), weight).mul_(scale)
            k, v = delta.view(2, *base_k.shape).unbind()
            if self.store.host_cos is not None:
                # The GPU writes delta-K in FP16 before rotating its two half-heads.
                x, y = k.to(base_k.dtype).float().chunk(2, dim=-1)
                cos, sin = self.store.host_cos[start:end], self.store.host_sin[start:end]
                k = torch.cat((x * cos - y * sin, x * sin + y * cos), dim=-1)
            result[i, 0].copy_(k.add_(base_k))
            result[i, 1].copy_(v.add_(base_v))
        return result

    @torch.no_grad()
    def compute(self):
        length = self.store.prefix_len
        for layer in range(self.store.layer_num):
            if self.stop.is_set():
                break
            weights = []
            for adapter in self.adapters:
                rank = adapter.r
                packed = adapter.layers[layer].w_combined_home[1, rank:3 * rank]
                # Original Q/K/V/O packing stores the two HF B matrices as [embed, rank].
                weights.append(packed.reshape(2, -1, rank).float().transpose(1, 2))
            for start in range(0, length, CPU_BLOCK_ROWS):
                if self.stop.is_set():
                    break
                end = min(start + CPU_BLOCK_ROWS, length)
                result = self._compute_block(layer, start, end, weights)
                with self.lock:
                    if self.stop.is_set():
                        break
                    self.blocks.append((layer, start // CPU_BLOCK_ROWS, result))
                    self.completed_rows += end - start

    @torch.no_grad()
    def upload_results(self):
        # handoff() froze these blocks. The CPU worker can still be finishing a
        # discarded block without delaying either result DMA or GPU reconstruction.
        pool, stream = self.runtime.mem_manager, self.runtime.copy_stream
        copied = 0
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            try:
                for layer, block, result in self.blocks:
                    for i, runs in enumerate(self.output_runs):
                        for logical, physical, size in runs[block]:
                            for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                                bank[layer].narrow(0, physical, size).copy_(
                                    result[i, side].narrow(0, logical, size), non_blocking=True)
                    copied += result.numel() * result.element_size()
            finally:
                # Keep pinned results and their destination slots alive even on copy failure.
                if stream is not None:
                    self.runtime.wait_for_dma(stream)
        return copied


class ToppingsFullReconstructRuntime(CpuBaselineFullReconstructRuntime):
    def __init__(self, static_store, mem_manager, cache, profiler=None):
        super().__init__(static_store, mem_manager, cache, profiler)
        # Static sources are initialized before constructing the runtime. Mirror the actual
        # FP16 BaseKV once per TP rank, outside the timed replay and all cold builds.
        self.host_base_k = [base.to("cpu", copy=True) for base in static_store.base_k]
        self.host_base_v = [base.to("cpu", copy=True) for base in static_store.base_v]
        device = static_store.base_k[0].device
        self.copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        if self.copy_stream is not None:
            # CDLL releases the Python GIL during the blocking wait. The other host
            # thread can keep submitting CPU operations or GPU kernels on its stream.
            self._stream_sync = ctypes.CDLL(torch._C.__file__).cudaStreamSynchronize
            self._stream_sync.argtypes = [ctypes.c_void_p]
            self._stream_sync.restype = ctypes.c_int
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="toppings",
                                          initializer=torch.cuda.set_device if self.copy_stream is not None else None,
                                          initargs=(device,))

    def wait_for_dma(self, stream):
        torch.cuda.check_error(self._stream_sync(stream.cuda_stream))

    def reset_transfer_stats(self):
        super().reset_transfer_stats()
        self.cpu_layer_tokens = 0
        self.gpu_layer_tokens = 0
        self.cpu_prefix_h2d_bytes = 0
        self.input_window_ms = 0.0

    def transfer_stats(self):
        prefix = self.static_store.layout.replace("-", "_")
        return {**super().transfer_stats(),
                f"{prefix}_cpu_layer_tokens": self.cpu_layer_tokens,
                f"{prefix}_gpu_layer_tokens": self.gpu_layer_tokens,
                f"{prefix}_cpu_prefix_h2d_bytes": self.cpu_prefix_h2d_bytes,
                f"{prefix}_input_window_ms": self.input_window_ms}

    def _upload_and_reconstruct(self, directories, misses, pages, infer_adapter, metadata, mini_slot_ids):
        job = _CpuPrefixJob(self, misses, infer_adapter, metadata)
        cpu_task = self.workers.submit(job.compute)
        copy_task = None
        copied = 0
        try:
            upload_start = perf_counter()
            self._upload_inputs(directories, misses, pages, infer_adapter)
            if mini_slot_ids.is_cuda:
                self.wait_for_dma(torch.cuda.current_stream(mini_slot_ids.device))
            cpu_rows = job.handoff()
            input_ms = (perf_counter() - upload_start) * 1000
            if cpu_rows:
                copy_task = self.workers.submit(job.upload_results)
            layer, first_row = divmod(cpu_rows, self.prefix_len)
            self._gpu_layers(infer_adapter, metadata, mini_slot_ids, layer, first_row)
        finally:
            job.handoff()  # Also stop on a partially submitted input transfer.
            try:
                cpu_task.result()
            finally:
                if copy_task is not None:
                    copied = copy_task.result()
        self.cpu_prefix_h2d_bytes += copied
        self.input_window_ms += input_ms
        self.cpu_layer_tokens += len(misses) * cpu_rows
        self.gpu_layer_tokens += len(misses) * (self.static_store.layer_num * self.prefix_len - cpu_rows)
