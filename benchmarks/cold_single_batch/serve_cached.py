"""Single-batch control with resident MiniKV and LoRA and cold reconstructed prefixes."""

import json
import os
import time
import uuid

import torch
from torch.nn.utils.rnn import pad_sequence

from benchmarks.cold_single_batch.serve_batch import start_batch_router
from slora.common.cpu_baseline import V1cacheJengaFullReconstructRuntime
from slora.common.lowra_layer_runtime import prepare_reconstruction_metadata, reconstruct_prefix_layer
from slora.common.prefix_modes import FULL_RECONSTRUCT, V1CACHE_JENGA2
from slora.server import api_server
from slora.server.io_struct import LowRAResetAck
from slora.server.router import manager
from slora.server.router.model_infer import model_rpc
from slora.server.router.model_infer.infer_adapter import LayerSerialBingxingAdapter


PREPARE = "benchmark-preload-cached-"


class CachedInputsRuntime(V1cacheJengaFullReconstructRuntime):
    @torch.no_grad()
    def preload(self, model, directories):
        infer, store, pool = model.infer_adapter, self.static_store, self.mem_manager
        if self.cache.entries or infer.adapter_dirs or pool.can_use_mem_size + pool.base_prefix_slots != pool.tot_size:
            raise RuntimeError("Preload requires an empty dynamic pool and prefix cache")
        if self.mini_h2d_bytes or self.weight_h2d_bytes:
            raise RuntimeError("Preload requires reset transfer counters")
        model.exposed_load_adapters(set(directories))
        for directory in directories:
            self.mini_h2d_bytes += store.upload_mini(directory, infer.mini_pages[directory], pool)
        self.prepare_prefill_weights(directories, infer)
        torch.cuda.synchronize(pool.device)
        assert set(infer.idx_map) == set(infer.mini_pages) == set(directories) and not infer.pending_weights
        assert infer.a_loc.is_cuda and all(pages.is_cuda for pages in infer.mini_pages.values())
        mini_slots = sum(pages.numel() for pages in infer.mini_pages.values())
        weight_slots = infer.a_loc.numel()
        assert pool.can_use_mem_size + mini_slots + weight_slots + pool.base_prefix_slots == pool.tot_size
        if not getattr(self, "verified_sources", False):
            verify_source_samples(model, directories)
            self.verified_sources = True
        return dict(ready_monotonic=time.monotonic(), adapter_dirs=list(directories), mini_slots=mini_slots,
                    device_sm_count=torch.cuda.get_device_properties(pool.device).multi_processor_count,
                    weight_slots=weight_slots, base_slots=pool.base_prefix_slots, free_slots=pool.can_use_mem_size,
                    total_slots=pool.tot_size, full_prefix_entries=len(self.cache.entries),
                    host_samples_match=self.verified_sources, **self.transfer_stats())

    @torch.no_grad()
    def acquire_many(self, requests, infer_adapter):
        requested = {request["adapter_dir"] for request in requests}
        if infer_adapter.pending_weights or not requested <= infer_adapter.mini_pages.keys():
            raise RuntimeError("A request reached prefill without resident MiniKV and LoRA")

        def build(misses, prefix_ids, indices):
            pool, store = self.mem_manager, self.static_store
            pages = pad_sequence([infer_adapter.mini_pages[d] for d in misses], batch_first=True)
            prefix_locs = torch.stack([indices[d] for d in misses])
            metadata = prepare_reconstruction_metadata(store, misses, infer_adapter, prefix_locs)
            options = self._paged_options(misses, split_kv=True)
            for layer in range(store.layer_num):
                reconstruct_prefix_layer(store, infer_adapter, metadata, layer,
                                         pool.key_buffer[layer], pool.value_buffer[layer],
                                         mini_slot_ids=pages, fuse_paged_k_rope=True, **options)

        return self.cache.acquire_many(requests, build)

    def transfer_stats(self):
        return dict(cached_mini_h2d_bytes=self.mini_h2d_bytes, cached_weight_h2d_bytes=self.weight_h2d_bytes,
                    cached_reconstruction_kernel=self.last_reconstruction_kernel,
                    cached_reconstruction_profile=self.last_reconstruction_profile)


def verify_source_samples(model, directories):
    """Check the final GPU pages against their host tensors before the unmeasured warm-up."""
    pool, infer, store = model.model.mem_manager, model.infer_adapter, model.lowra_runtime.static_store
    for directory in directories:
        adapter = model.adapters[model.adapter_id[directory]]
        rank = adapter.r
        pages = infer.mini_pages[directory]
        offsets = [0, store.prefix_len * rank // 2, store.prefix_len * rank - 1]
        ix = pages.new_tensor(offsets)
        start = int(infer.a_start[infer.idx_map[directory]])
        # The resident page table addresses logical Q,K,V,O. Host weights are packed K,V,Q,O.
        logical = infer.a_loc[start:start + 4 * rank:rank]
        for layer in (0, store.layer_num - 1):
            for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                matrix = bank[layer].view(-1, pool.cell_size)
                values = matrix[pages[ix // pool.cell_size], ix % pool.cell_size].cpu()
                assert torch.equal(values, store.host_mini[directory][layer, side].flatten()[offsets])
                host = adapter.layers[layer].w_combined_home[side].view(4 * rank, pool.cell_size)
                assert torch.equal(matrix[logical, -1].cpu(), host[[2 * rank, 0, rank, 3 * rank], -1])


def create_cached_adapter(pool, stream, mode, layout, prefix_len):
    assert mode == FULL_RECONSTRUCT and layout == V1CACHE_JENGA2
    return LayerSerialBingxingAdapter.init(pool, stream, layout=layout, prefix_len=prefix_len)


def create_cached_runtime(layout, store, pool, cache, profiler=None, kv_b_first=False, **options):
    assert layout == V1CACHE_JENGA2 and options["reconstruction_kernel"] == "bounded"
    return CachedInputsRuntime(store, pool, cache, profiler, **options)


def start_cached_router(*args):
    model_rpc.create_paged_infer_adapter = create_cached_adapter
    model_rpc.create_full_reconstruct_runtime = create_cached_runtime
    original_reset = manager.RouterManager._reset_lowra_runtime
    directories = json.loads(os.environ["SLORA_CACHED_BATCH_ADAPTERS"])

    async def control(router, request_id):
        if not request_id.startswith(PREPARE):
            return await original_reset(router, request_id)
        try:
            if router.world_size != 1 or router.running_batch is not None or router.req_queue.waiting_req_list:
                raise RuntimeError("Cached preload requires an idle TP=1 router")
            model = router.model_rpcs[0].model
            evidence = model.lowra_runtime.preload(model, directories)
            ack = LowRAResetAck(request_id, True, "Cached inputs ready", evidence)
        except Exception as exc:
            ack = LowRAResetAck(request_id, False, repr(exc))
        router.send_to_detokenization.send_pyobj(ack)

    manager.RouterManager._reset_lowra_runtime = control
    return start_batch_router(*args)


@api_server.app.post("/benchmark/prepare_cached_inputs")
async def prepare_inputs(operation_id: uuid.UUID):
    status, result = await api_server.httpserver_manager.reset_lowra_runtime(PREPARE + operation_id.hex)
    return api_server.JSONResponse(result, status_code=status)


if __name__ == "__main__":
    api_server.torch.multiprocessing.set_start_method("spawn")
    api_server.start_router_process = start_cached_router
    api_server.main()
