"""S-LoRA FIFO admission with full-prefix sharing and inactive-cache LRU."""

import uuid

from slora.common.prefix_modes import TOKEN_ROW_MINI_LAYOUTS, mini_kv_slots
from ..io_struct import Batch
from .req_queue import ReqQueue


def private_or_mini_peak(private_peak, running, misses, prefix_len, ranks, slot_width, layout="resident"):
    if layout in TOKEN_ROW_MINI_LAYOUTS:
        # One full input slot per cold token, alongside the output and all private KV.
        return private_peak + len(misses) * prefix_len
    if slot_width is None or not misses:
        return private_peak
    # The last sampled token has no KV yet. Incoming private KV is allocated after reconstruction.
    live_private = sum(req.input_len + max(0, len(req.output_ids) - 1) for req in running)
    mini = sum(mini_kv_slots(prefix_len, ranks[d], slot_width) for d in misses)
    return max(private_peak, live_private + mini)


class FullReprefillReqQueue(ReqQueue):
    def __init__(self, max_total_tokens, batch_max_tokens, running_max_req_size, prefix_len,
                 mini_slot_width=None, full_reconstruct_layout="resident"):
        super().__init__(max_total_tokens, batch_max_tokens, running_max_req_size)
        if prefix_len <= 0:
            raise ValueError("full reprefill requires a positive prefix length")
        self.prefix_len = int(prefix_len)
        self.mini_slot_width = mini_slot_width
        self.full_reconstruct_layout = full_reconstruct_layout
        self.prefix_cache_state = {}

    def update_prefix_cache_state(self, state):
        self.prefix_cache_state = state or {}

    @staticmethod
    def _private_peak(running, selected):
        lengths = [(req.input_len + len(req.output_ids),
                    max(0, req.max_output_len - len(req.output_ids) - 1))
                   for req in running]
        lengths.extend((req.input_len + 1, req.max_output_len - 1) for req in selected)
        lengths.sort(key=lambda length: -length[1])
        cumulative, peak = 0, 0
        for count, (processed, remaining) in enumerate(lengths, 1):
            cumulative += processed
            peak = max(peak, cumulative + count * remaining)
        return peak

    def generate_new_batch(self, current_batch, lora_ranks):
        running = current_batch.reqs if current_batch is not None else []
        if len(running) >= self.running_max_req_size:
            return None
        state = self.prefix_cache_state
        cached = set(state.get("cached_lora_dirs", ()))
        inactive = set(state.get("inactive_lora_dirs", ()))
        last_used = state.get("last_used", {})
        prefix_sizes = state.get("prefix_sizes", {})
        pinned = set(state.get("pinned_lora_dirs", ()))
        selected, evictions = [], []
        for req in self.waiting_req_list:
            if req.aborted:
                continue
            trial = selected + [req]
            if len(running) + len(trial) > self.running_max_req_size:
                break
            needed = {request.adapter_dir for request in running + trial}
            if None in needed:
                raise ValueError("full reprefill requires a LoRA for every request")
            victims = list(evictions)
            resident = cached - set(victims)
            misses = {request.adapter_dir for request in trial} - resident
            prefill_tokens = sum(request.input_len for request in trial) + len(misses) * self.prefix_len
            if prefill_tokens > self.batch_max_tokens:
                break
            private_peak = private_or_mini_peak(self._private_peak(running, trial), running, misses,
                                                self.prefix_len, lora_ranks, self.mini_slot_width,
                                                self.full_reconstruct_layout)
            adapter_slots = sum(4 * lora_ranks[directory] for directory in needed)

            def required_slots():
                prefix_slots = sum(prefix_sizes.get(directory, self.prefix_len)
                                   for directory in resident | needed)
                return private_peak + adapter_slots + prefix_slots

            # Plan eviction only; a rejected candidate must not mutate the live cache.
            candidates = sorted((resident & inactive) - needed - pinned,
                                key=lambda directory: (last_used.get(directory, 0), directory))
            limit = self.max_total_tokens
            if self.mini_slot_width is None and self.full_reconstruct_layout not in TOKEN_ROW_MINI_LAYOUTS:
                limit -= 1
            while required_slots() > limit and candidates:
                victim = candidates.pop(0)
                resident.remove(victim)
                victims.append(victim)
            if required_slots() > limit:
                break
            selected, evictions = trial, victims
        if not selected:
            return None
        selected_ids = {req.request_id for req in selected}
        self.waiting_req_list = [req for req in self.waiting_req_list
                                 if not req.aborted and req.request_id not in selected_ids]
        batch = Batch(uuid.uuid4().hex, selected)
        batch.lowra_evict_prefix_lora_dirs = evictions
        batch.prefix_prefill_tokens = (len({req.adapter_dir for req in selected}
                                           - (cached - set(evictions))) * self.prefix_len)
        batch.prefill_token_num = batch.input_tokens() + batch.prefix_prefill_tokens
        return batch
