"""Stream complete host prefixes through two layer-sized GPU banks on every forward."""

from concurrent.futures import wait

import torch

from slora.common.attentionstore import StagedPrefixUploader, _destination_chunks
from slora.common.full_reprefill import FullPrefixFrame, FullReprefillRuntime
from slora.common.lowra_layer_runtime import profile_interval
from slora.common.prefix_modes import LAYER_SERIAL_ATTENTIONSTORE, layer_workspace_banks


class LayerSerialAttentionStoreRuntime(FullReprefillRuntime, StagedPrefixUploader):
    def __init__(self, bank, workspace_lora_limit=None, profiler=None):
        super().__init__(len(bank.prefix_ids), bank.pool, cache=None, profiler=profiler)
        self.mode = LAYER_SERIAL_ATTENTIONSTORE
        self.workspace_lora_limit = workspace_lora_limit
        self._init_uploader(bank.pool, bank)
        self.reset_transfer_stats()

    def reset_transfer_stats(self):
        self.h2d_bytes = 0
        self.prefix_loads = 0

    def transfer_stats(self):
        return dict(layer_serial_attentionstore_h2d_bytes=self.h2d_bytes,
                    layer_serial_attentionstore_prefix_loads=self.prefix_loads,
                    layer_serial_attentionstore_host_entries=len(self.bank.entries),
                    layer_serial_attentionstore_host_aliased=len(self.bank.entries) < len(self.bank.source_for))

    def capture_prefix(self, directory, prefill):
        # Capture each layer's rotated K and its V before ordinary LoRA prefill
        # overwrites the dense buffers with the following layer's outputs.
        layers = []

        def capture(key, value):
            layers.append((key.cpu(), value.cpu()))

        prefill([directory], self.bank.prefix_ids, None, capture_kv=capture)
        self.bank.entries[directory] = layers

    def validate_requests(self, requests):
        for request in requests:
            if request["adapter_dir"] not in self.bank.source_for:
                raise ValueError("request adapter has no CPU prefix")
            if tuple(request.get("prefix_input_ids") or ()) != self.bank.prefix_ids:
                raise ValueError("request prefix does not match the CPU bank")

    def prepare(self, adapter_dirs, infer_adapter=None, prefix_by_dir=None, reserve_tokens=0):
        unique, request_ids = self.index_cache.request_mapping(adapter_dirs, self.device)
        if self.workspace_lora_limit is not None and len(unique) > self.workspace_lora_limit:
            raise RuntimeError("unique LoRAs exceed the configured workspace limit")
        entries = [self.bank.entries[self.bank.source_for[d]] for d in unique]
        pool = self.mem_manager
        rows = layer_workspace_banks(self.mode, pool.layer_num) * len(unique) * self.prefix_len
        slots = pool.alloc_layer_workspace(rows)
        try:
            tables = slots.view(-1, len(unique), self.prefix_len)
            return LayerSerialAttentionStoreFrame(self, tables, entries, request_ids)
        except Exception:
            pool.free_layer_workspace()
            raise

    def upload_layer(self, layer, entries, destinations, available):
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream), torch.no_grad():
            if available is not None:
                self.copy_stream.wait_event(available)
            try:
                pool = self.mem_manager
                with profile_interval(self.profiler, "host_prefetch", layer, self.copy_stream):
                    for entry, chunks in zip(entries, destinations):
                        key, value = entry[layer]
                        self._copy_tensor(key, pool.prefix_workspace_k, chunks)
                        self._copy_tensor(value, pool.prefix_workspace_v, chunks)
                return self.copy_stream.record_event()
            except Exception:
                # Even a partially submitted copy may still be reading a pinned slab.
                self.copy_stream.synchronize()
                raise


class LayerSerialAttentionStoreFrame(FullPrefixFrame):
    def __init__(self, runtime, tables, entries, request_ids):
        super().__init__(runtime, tables[0], request_ids)
        self.tables = tables
        self.entries = entries
        self.destinations = [[_destination_chunks(row, runtime.bank.staging_rows) for row in bank]
                             for bank in tables.cpu()]
        self.uploads = []
        self.finished = False
        self._submit(0, torch.cuda.current_stream(runtime.device).record_event())

    def _submit(self, layer, available=None):
        bank = layer % len(self.tables)
        self.uploads.append(self.runtime.executor.submit(
            self.runtime.upload_layer, layer, self.entries, self.destinations[bank], available))

    def prefix_index_table(self, layer_id):
        return self.tables[layer_id % len(self.tables)]

    def buffers(self, layer_id):
        pool = self.runtime.mem_manager
        return pool.prefix_workspace_k, pool.prefix_workspace_v

    def before_layer(self, layer_id):
        if layer_id == 0 and len(self.tables) == 2:
            self._submit(1)

    def before_attention(self, layer_id):
        # The worker returns only after recording the event for both K and V.
        with profile_interval(self.runtime.profiler, "wait_prefix", layer_id):
            torch.cuda.current_stream(self.runtime.device).wait_event(self.uploads[layer_id].result())

    def after_attention(self, layer_id):
        following = layer_id + 2
        if following < self.runtime.mem_manager.layer_num:
            consumed = torch.cuda.current_stream(self.runtime.device).record_event()
            self._submit(following, consumed)

    def finish(self):
        if self.finished:
            return
        try:
            # Join every host submission, including lookahead on an aborted forward.
            wait(self.uploads)
            for upload in self.uploads:
                upload.result()
            if len(self.uploads) == self.runtime.mem_manager.layer_num:
                self.runtime.prefix_loads += len(self.entries)
        finally:
            torch.cuda.current_stream(self.runtime.device).wait_stream(self.runtime.copy_stream)
            self.runtime.mem_manager.free_layer_workspace()
            self.finished = True
