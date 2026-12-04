"""Layer-wise prefetch of host or SSD prefix KV into the serving pool."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing

import torch

from slora.common.full_reprefill import FullPrefixFrame, FullPrefixKVCache, FullReprefillRuntime
from slora.common.mem_allocator import contiguous_slot_runs
from slora.common.prefix_modes import ATTENTIONSTORE, IMPRESS
from slora.common.prefix_source_cache import ActivePrefixCache
from slora.common.ssd_prefix import STAGING_BYTES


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
            if torch.is_tensor(spans):
                # Impress scatters sampled rows in one GPU operation per DMA chunk.
                dst.index_copy_(0, spans, slab[:len(rows)].to(dst.device, non_blocking=True))
            else:
                for offset, physical, count in spans:
                    payload = slab.narrow(0, offset, count)
                    dst.narrow(0, physical, count).copy_(payload, non_blocking=True)
            self.h2d_bytes += rows.numel() * rows.element_size()
            self.staging_used[index] = self.copy_stream.record_event()
            self.next_slab = 1 - index


class AttentionStoreCache(ActivePrefixCache, StagedPrefixUploader):
    def __init__(self, prefix_len, pool, bank):
        mode = IMPRESS if bank.impress_order is not None else ATTENTIONSTORE
        super().__init__(prefix_len, pool, mode, bank=bank)
        self._init_uploader(pool, bank)
        self.pending = {}

    def reset_access_stats(self):
        super().reset_access_stats()
        self.h2d_loads = 0
        self.h2d_bytes = 0
        self.ssd_loads = 0
        if self.bank.ssd is not None:
            self.bank.ssd.read_bytes = 0

    def access_stats(self):
        stats = dict(super().access_stats(), prefix_h2d_loads=self.h2d_loads, prefix_h2d_bytes=self.h2d_bytes)
        if self.bank.ssd_dir is not None:
            stats.update(ssd_physical_entries=int(self.bank.ssd is not None),
                         ssd_logical_entries=len(self.bank.source_for) - len(self.bank.physical_dirs),
                         prefix_ssd_loads=self.ssd_loads, prefix_ssd_payload_bytes=self.ssd_loads * self.bank.transfer_bytes,
                         prefix_ssd_read_bytes=self.bank.ssd.read_bytes if self.bank.ssd else 0,
                         prefix_staging_budget_bytes=STAGING_BYTES)
        return stats

    def acquire_many(self, requests, build_prefixes):
        return FullPrefixKVCache.acquire_many(self, requests, self._start_load)

    def _start_load(self, directories, prefix_ids, locations):
        if tuple(prefix_ids) != self.bank.prefix_ids:
            raise ValueError("prefix token IDs differ from the prefilled CPU bank")
        sources = []
        for directory in directories:
            source = self.bank.source_for[directory]
            entry = None if self.bank.ssd is not None and source == self.bank.ssd_source else self.bank.entries[source]
            slots = locations[directory]
            padding = None
            if self.bank.impress_order is None:
                chunks = _destination_chunks(slots, self.bank.staging_rows)
            else:
                ordered = slots.index_select(0, self.bank.impress_order)
                ordered.record_stream(self.copy_stream)
                chunks = ordered[:self.bank.transfer_tokens].split(self.bank.staging_rows)
                padding = ordered[self.bank.transfer_tokens:]
            sources.append((entry, chunks, padding))
        load = _PrefixLoad(directories, len(self.mem_manager.key_buffer))
        # Earlier readers of recycled pool slots run on the serving stream.
        available = torch.cuda.current_stream(self.device).record_event()
        self.executor.submit(self._upload, load, sources, available)
        self.pending.update(dict.fromkeys(directories, load))

    def _upload(self, load, sources, available):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream), torch.no_grad(), ExitStack() as stack:
                self.copy_stream.wait_event(available)
                cold_count = sum(entry is None for entry, _, _ in sources)
                tokens = self.bank.transfer_tokens
                if cold_count and tokens:
                    reads = stack.enter_context(closing(self.bank.ssd.prefetch(cold_count, tokens)))
                for layer, ready in enumerate(load.layers):
                    for entry, chunks, padding in sources:
                        destinations = self.mem_manager.key_buffer[layer], self.mem_manager.value_buffer[layer]
                        if padding is not None and padding.numel():
                            for dst in destinations:
                                dst.index_fill_(0, padding, 0)
                        if tokens:
                            pair = next(reads) if entry is None else entry[layer]
                            for src, dst in zip(pair, destinations):
                                self._copy_tensor(src[:tokens], dst, chunks)
                    event = self.copy_stream.record_event()
                    if layer == len(load.layers) - 1:
                        self.h2d_loads += len(sources)
                        self.ssd_loads += cold_count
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
        self.mode = cache.source_mode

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
