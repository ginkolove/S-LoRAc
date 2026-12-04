"""Restore complete LoRA prefix KV from each layer's post-RMSNorm attention input.

Final KV lives in the usual request slots. A worker shares two whole-layer GPU
buffers across misses so that H2D for layer i+1 can overlap K/V projection for i.
"""

from dataclasses import dataclass
import fcntl
import mmap
import os
from pathlib import Path
import tempfile

import torch

from slora.common.full_reprefill import FullPrefixKVCache
from slora.common.prefix_modes import HCACHE
from slora.common.prefix_source_cache import HostPrefixBank
from slora.common.ssd_prefix import _aligned
from slora.models.llama.triton_kernel.rotary_emb import rotary_emb_fwd


@dataclass(frozen=True)
class HCacheWorkspace:
    """Allocation sizes shared by the FP16 MHA worker and router."""

    prefix_len: int
    hidden_size: int
    layers: int
    max_rank: int

    @property
    def projection_rows(self):
        return min(self.prefix_len, max(1, (16 << 20) // (2 * self.hidden_size)))

    @property
    def hidden_bytes(self):
        return 2 * self.prefix_len * self.hidden_size * 2

    @property
    def gpu_bytes(self):
        tile = self.projection_rows * (self.hidden_size + self.max_rank)
        weights = 2 * self.max_rank * self.hidden_size
        return self.hidden_bytes + 2 * (tile + weights)

    @property
    def pool_slots(self):
        slot_bytes = 4 * self.layers * self.hidden_size
        return (self.gpu_bytes + slot_bytes - 1) // slot_bytes


class HiddenStateBank:
    """Immutable DRAM sources and aligned SSD layers, optionally shared for benchmark replay."""

    def __init__(self, prefix_ids, adapter_dirs, plan, byte_cap=None, ssd_dir=None, *, share_ssd=False):
        self.prefix_ids = tuple(prefix_ids)
        self.directories = tuple(adapter_dirs)
        if (not self.directories or len(set(self.directories)) != len(self.directories)
                or len(self.prefix_ids) != plan.prefix_len or not self.prefix_ids):
            raise ValueError("HCache needs distinct adapters and one nonempty prefix")
        self.shape = (plan.prefix_len, plan.hidden_size)
        self.layers = plan.layers
        self.layer_bytes = plan.prefix_len * plan.hidden_size * 2
        self.entry_bytes = self.layers * self.layer_bytes
        self.stride = _aligned(self.layer_bytes)
        self.host_staging_bytes = 2 * (self.stride + mmap.PAGESIZE - 1)
        available = max(0, HostPrefixBank.available_host_bytes() * 9 // 10 - self.host_staging_bytes)
        self.byte_cap = available if byte_cap is None else min(byte_cap, available)
        resident_count = min(len(self.directories), self.byte_cap // self.entry_bytes)
        cold = self.directories[resident_count:]
        if cold and ssd_dir is None:
            raise ValueError(f"HCache DRAM fits {resident_count} of {len(self.directories)} adapter prefixes. "
                             "Increase the host budget or supply --prefix-ssd-dir for overflow.")
        self.entries = {}
        self.ssd_dir = ssd_dir
        self.share_ssd = share_ssd
        self.shared_ssd_source = None
        self.spill_indices = {}
        self.file = None
        if cold:
            self._reserve_ssd(cold)
        self.read_bytes = 0

    @property
    def ssd_physical_entries(self):
        return len(set(self.spill_indices.values()))

    def _reserve_ssd(self, directories):
        if self.file is None:
            Path(self.ssd_dir).mkdir(parents=True, exist_ok=True)
            self.file = tempfile.TemporaryFile(dir=self.ssd_dir, buffering=0)
        start = len(self.spill_indices)
        count = 1 if self.share_ssd else start + len(directories)
        self.file.truncate(count * self.layers * self.stride)
        if self.share_ssd:
            self.spill_indices.update(dict.fromkeys(directories, 0))
        else:
            self.spill_indices.update((d, start + i) for i, d in enumerate(directories))

    def _offset(self, directory, layer):
        return (self.spill_indices[directory] * self.layers + layer) * self.stride

    def capture_prefix(self, directory, prefill):
        # Concurrent workers may consume RAM between the initial capacity check and capture.
        resident = directory not in self.spill_indices
        if resident:
            captured_bytes = len(self.entries) * self.entry_bytes
            available = HostPrefixBank.available_host_bytes()
            if captured_bytes + self.entry_bytes > (available + captured_bytes) * 9 // 10:
                if self.ssd_dir is None:
                    raise ValueError(f"HCache DRAM can no longer fit {directory}. Supply --prefix-ssd-dir for overflow.")
                self._reserve_ssd([directory])
                resident = False
        if not resident and self.shared_ssd_source is not None:
            return
        layers = []
        next_layer = 0

        def capture(layer, hidden):
            nonlocal next_layer
            if layer != next_layer or hidden.shape != self.shape or hidden.dtype != torch.float16:
                raise ValueError("invalid layer, shape or dtype in HCache prefix capture")
            source = hidden.detach().to(device="cpu", copy=True).contiguous()
            if resident:
                layers.append(source)
            else:
                data = memoryview(source.numpy()).cast("B")
                if os.pwrite(self.file.fileno(), data, self._offset(directory, layer)) != self.layer_bytes:
                    raise OSError("short write while capturing HCache prefix")
            next_layer += 1

        prefill([directory], self.prefix_ids, None, capture_hidden=capture)
        if next_layer != self.layers:
            raise RuntimeError("incomplete HCache prefix capture")
        if resident:
            self.entries[directory] = layers
        elif self.share_ssd:
            self.shared_ssd_source = directory

    def finish_capture(self):
        if self.file is not None:
            fd = self.file.fileno()
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)

    def make_slab(self):
        storage = torch.empty(self.stride + mmap.PAGESIZE - 1, dtype=torch.uint8, device="cpu", pin_memory=True)
        return storage.narrow(0, -storage.data_ptr() % mmap.PAGESIZE, self.stride)

    def read_layer(self, directory, layer, slab):
        hidden = slab[:self.layer_bytes].view(torch.float16).view(self.shape)
        if directory in self.entries:
            hidden.copy_(self.entries[directory][layer])
        else:
            size = os.preadv(self.file.fileno(), [memoryview(slab.numpy())], self._offset(directory, layer))
            self.read_bytes += size
            if size != self.stride:
                raise OSError(f"short HCache SSD read for {directory}, layer {layer}: {size}/{self.stride}")
        return hidden


class HCachePrefixCache(FullPrefixKVCache):
    """Two full H layers per GPU. The regular prefix entry owns all final KV slots."""

    def __init__(self, model, infer_adapter, bank, plan):
        self.model = model
        self.infer_adapter = infer_adapter
        self.bank = bank
        self.plan = plan
        pool = model.mem_manager
        device = pool.key_buffer[0].device
        options = dict(device=device, dtype=pool.dtype)
        self.hidden = torch.empty((2, plan.prefix_len, plan.hidden_size), **options)
        self.output = torch.empty((plan.projection_rows, plan.hidden_size), **options)
        self.low_rank = torch.empty(plan.projection_rows * plan.max_rank, **options)
        self.weights = torch.empty((2, plan.max_rank, pool.head_num, pool.head_dim), **options)
        self.host_slabs = [bank.make_slab(), bank.make_slab()]
        self.copy_stream = torch.cuda.Stream(device=device)
        self.copy_stream.wait_stream(torch.cuda.current_stream(device))
        super().__init__(plan.prefix_len, pool, reuse_next_batch=True)

    def reset_access_stats(self):
        super().reset_access_stats()
        self.h2d_loads = self.h2d_bytes = self.ssd_loads = self.ssd_payload_bytes = 0
        self.bank.read_bytes = 0

    def access_stats(self):
        bank = self.bank
        stats = dict(super().access_stats(), source_mode=HCACHE,
                     host_prefix_entries=len(bank.entries), host_prefix_logical_entries=len(bank.directories),
                     host_prefix_entry_bytes=bank.entry_bytes, host_prefix_bytes=len(bank.entries) * bank.entry_bytes,
                     host_prefix_pool_cap_bytes=bank.byte_cap, host_prefix_aliased=False,
                     prefix_h2d_loads=self.h2d_loads, prefix_h2d_bytes=self.h2d_bytes,
                     hcache_hidden_buffer_bytes=self.plan.hidden_bytes, hcache_workspace_bytes=self.plan.gpu_bytes,
                     hcache_workspace_slots=self.plan.pool_slots, hcache_host_staging_bytes=bank.host_staging_bytes)
        if bank.ssd_dir is not None:
            stats.update(ssd_physical_entries=bank.ssd_physical_entries, ssd_logical_entries=len(bank.spill_indices),
                         prefix_ssd_loads=self.ssd_loads, prefix_ssd_read_bytes=bank.read_bytes,
                         prefix_ssd_payload_bytes=self.ssd_payload_bytes,
                         hcache_ssd_storage_bytes=bank.ssd_physical_entries * bank.layers * bank.stride)
        return stats

    def _record_prefix_builds(self, misses):
        # The base counters measure full token prefills. HCache counts transfers independently.
        pass

    def acquire_many(self, requests, build_prefixes):
        return super().acquire_many(requests, self._restore)

    def _validate_prefix_inputs(self, requests):
        prefix_ids = super()._validate_prefix_inputs(requests)
        if prefix_ids != self.bank.prefix_ids:
            raise ValueError("prefix token IDs differ from the captured HCache prefix")
        return prefix_ids

    @torch.no_grad()
    def _restore(self, directories, prefix_ids, locations):
        compute = torch.cuda.current_stream(self.hidden.device)
        uploaded, consumed = [None, None], [None, None]
        try:
            for directory in directories:
                adapter = self.infer_adapter
                index = adapter.idx_map[directory]
                rank = int(adapter.a_len[index]) // 4
                start = int(adapter.a_start[index]) + rank
                k_pages, v_pages = adapter.a_loc[start:start + 2 * rank].split(rank)
                scale = float(adapter.a_scaling[index])
                slots = locations[directory]
                on_ssd = directory in self.bank.spill_indices
                # MemoryAllocator.alloc returns ascending physical slots.
                first = int(slots[0])
                if int(slots[-1]) - first + 1 != len(slots):
                    first = None
                for layer in range(self.bank.layers):
                    side = layer % 2
                    if uploaded[side] is not None:
                        uploaded[side].synchronize()  # The CPU can now refill its pinned slab.
                    source = self.bank.read_layer(directory, layer, self.host_slabs[side])
                    if on_ssd:
                        self.ssd_payload_bytes += self.bank.layer_bytes
                    hidden = self.hidden[side]
                    with torch.cuda.stream(self.copy_stream):
                        if consumed[side] is not None:
                            self.copy_stream.wait_event(consumed[side])
                        hidden.copy_(source, non_blocking=True)
                        uploaded[side] = self.copy_stream.record_event()
                    self.h2d_bytes += self.bank.layer_bytes
                    compute.wait_event(uploaded[side])
                    self._project_layer(layer, hidden, k_pages, v_pages, scale, slots, first)
                    consumed[side] = compute.record_event()
                self.h2d_loads += 1
                self.ssd_loads += int(on_ssd)
        finally:
            # Also drain a partial restore before acquire_many rolls back its physical slots.
            try:
                self.copy_stream.synchronize()
            finally:
                compute.synchronize()

    def _project_layer(self, layer, hidden, k_pages, v_pages, scale, slots, first):
        pool = self.mem_manager
        width = self.plan.hidden_size
        base = self.model.trans_layers_weight[layer]
        keys, values = pool.key_buffer[layer], pool.value_buffer[layer]
        for is_key, weight, pages, destination in ((True, base.k_weight_, k_pages, keys),
                                                    (False, base.v_weight_, v_pages, values)):
            rank = pages.numel()
            a, b = self.weights[:, :rank].unbind(0)
            torch.index_select(keys, 0, pages, out=a)
            torch.index_select(values, 0, pages, out=b)
            # The unified pool packs HF A as [rank, D] and HF B as [D, rank].
            for start in range(0, self.prefix_len, self.plan.projection_rows):
                tile = hidden[start:start + self.plan.projection_rows]
                count = len(tile)
                out = (self.output[:count] if first is None else
                       destination.narrow(0, first + start, count).view(count, width))
                low = self.low_rank[:count * rank].view(count, rank)
                torch.mm(tile, weight, out=out)
                torch.mm(tile, a.view(rank, width).T, out=low)
                torch.addmm(out, low, b.view(width, rank).T, alpha=scale, out=out)
                projected = out.view(count, pool.head_num, pool.head_dim)
                if is_key:
                    rotary_emb_fwd(projected, self.model._cos_cached[start:start + count],
                                   self.model._sin_cached[start:start + count])
                if first is None:
                    destination.index_copy_(0, slots[start:start + count], projected)
