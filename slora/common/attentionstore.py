"""Layer-wise prefetch of complete DRAM-resident prefix KV into the serving pool."""

from concurrent.futures import Future, ThreadPoolExecutor, wait

import torch

from slora.common.full_reprefill import FullPrefixFrame, FullPrefixKVCache, FullReprefillRuntime
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import ATTENTIONSTORE
from slora.common.prefix_source_cache import ActivePrefixCache


def _destination_chunks(slots, rows_per_chunk):
    """Map each contiguous host chunk to its final (possibly scattered) GPU slots."""
    chunks = [[] for _ in range(0, len(slots), rows_per_chunk)]
    for logical, physical, remaining in contiguous_slot_runs(slots):
        while remaining:
            chunk, offset = divmod(logical, rows_per_chunk)
            count = min(remaining, rows_per_chunk - offset)
            chunks[chunk].append((offset, physical, count))
            logical += count
            physical += count
            remaining -= count
    return chunks


class _PrefixLoad:
    def __init__(self, directories, layer_count):
        self.directories = tuple(directories)
        # A CUDA wait only works after the producer has recorded the event.
        self.layers = [Future() for _ in range(layer_count)]


class StagedPrefixUploader:
    """Copy pageable host K/V through two reusable pinned slabs on a single worker."""

    def _init_uploader(self, pool, bank):
        self.bank = bank
        example = pool.key_buffer[0]
        self.device = example.device
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="attentionstore")
        shape = (bank.staging_rows, *example.shape[1:])
        self.staging = [torch.empty(shape, dtype=example.dtype, device="cpu", pin_memory=True)
                        for _ in range(2)]
        self.staging_used = [None, None]
        self.next_slab = 0

    def _copy_tensor(self, src, dst, chunks):
        for rows, spans in zip(src.split(self.bank.staging_rows), chunks):
            index = self.next_slab
            consumed = self.staging_used[index]
            if consumed is not None:
                consumed.synchronize()
            slab = self.staging[index]
            slab[:len(rows)].copy_(rows)
            for offset, physical, count in spans:
                payload = slab.narrow(0, offset, count)
                dst.narrow(0, physical, count).copy_(payload, non_blocking=True)
                self.h2d_bytes += payload.numel() * payload.element_size()
            self.staging_used[index] = self.copy_stream.record_event()
            self.next_slab = 1 - index


class AttentionStoreCache(ActivePrefixCache, StagedPrefixUploader):
    def __init__(self, prefix_len, pool, bank):
        super().__init__(prefix_len, pool, ATTENTIONSTORE, bank=bank)
        self._init_uploader(pool, bank)
        self.pending = {}

    def reset_access_stats(self):
        super().reset_access_stats()
        self.h2d_loads = 0
        self.h2d_bytes = 0

    def access_stats(self):
        return dict(super().access_stats(), prefix_h2d_loads=self.h2d_loads,
                    prefix_h2d_bytes=self.h2d_bytes)

    def acquire_many(self, requests, build_prefixes):
        return FullPrefixKVCache.acquire_many(self, requests, self._start_load)

    def _start_load(self, directories, prefix_ids, locations):
        if tuple(prefix_ids) != self.bank.prefix_ids:
            raise ValueError("prefix token IDs differ from the prefilled CPU bank")
        sources = []
        for directory in directories:
            entry = self.bank.entries[self.bank.source_for[directory]]
            chunks = _destination_chunks(locations[directory], self.bank.staging_rows)
            sources.append((entry, chunks))
        load = _PrefixLoad(directories, len(self.mem_manager.key_buffer))
        # Earlier readers of recycled pool slots run on the serving stream.
        available = torch.cuda.current_stream(self.device).record_event()
        self.executor.submit(self._upload, load, sources, available)
        self.pending.update(dict.fromkeys(directories, load))

    def _upload(self, load, sources, available):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream), torch.no_grad():
                self.copy_stream.wait_event(available)
                for layer, ready in enumerate(load.layers):
                    for entry, chunks in sources:
                        key, value = entry[layer]
                        self._copy_tensor(key, self.mem_manager.key_buffer[layer], chunks)
                        self._copy_tensor(value, self.mem_manager.value_buffer[layer], chunks)
                    event = self.copy_stream.record_event()
                    if layer == len(load.layers) - 1:
                        self.h2d_loads += len(sources)
                    ready.set_result(event)
        except Exception as exc:
            # The slab or destination can be reused only after any partial DMA completes.
            try:
                self.copy_stream.synchronize()
            finally:
                for ready in load.layers:
                    if not ready.done():
                        ready.set_exception(exc)

    def finish_load(self, load):
        load.layers[-1].result().synchronize()
        for directory in load.directories:
            if self.pending.get(directory) is load:
                del self.pending[directory]

    def _drain_for_removal(self, directory):
        load = self.pending.get(directory)
        if load is None:
            return
        try:
            self.finish_load(load)
        except Exception:
            # A failed entry can be discarded; its siblings must still report the failure.
            self.copy_stream.synchronize()
            del self.pending[directory]

    def evict(self, directory):
        entry = self.entries.get(directory)
        if entry is not None and entry.ref_count == 0:
            self._drain_for_removal(directory)
        return super().evict(directory)

    def wait_for_idle_uploads(self):
        # Include transfers for requests cancelled before their first forward in reset statistics.
        if self.pending and not any(entry.ref_count for entry in self.entries.values()):
            wait([load.layers[-1] for load in set(self.pending.values())])

    def clear_metadata_if_inactive(self):
        if not any(entry.ref_count for entry in self.entries.values()):
            for directory in tuple(self.pending):
                self._drain_for_removal(directory)
        return super().clear_metadata_if_inactive()


class AttentionStoreRuntime(FullReprefillRuntime):
    def __init__(self, prefix_len, pool, cache, profiler=None):
        super().__init__(prefix_len, pool, cache, profiler)
        self.mode = ATTENTIONSTORE

    def prepare(self, adapter_dirs, infer_adapter=None, prefix_by_dir=None, reserve_tokens=0):
        frame = super().prepare(adapter_dirs, infer_adapter, prefix_by_dir, reserve_tokens)
        pending = self.cache.pending
        loads = tuple(dict.fromkeys(pending[d] for d in adapter_dirs if d in pending))
        if loads:
            return AttentionStoreFrame(self, frame.prefix_locs, frame.prefix_request_ids, loads)
        return frame


class AttentionStoreFrame(FullPrefixFrame):
    def __init__(self, runtime, prefix_locs, request_ids, loads):
        super().__init__(runtime, prefix_locs, request_ids)
        self.loads = loads

    def before_attention(self, layer_id):
        stream = torch.cuda.current_stream(self.prefix_locs.device)
        for load in self.loads:
            stream.wait_event(load.layers[layer_id].result())

    def finish(self):
        for load in self.loads:
            self.runtime.cache.finish_load(load)
        self.loads = ()
