import asyncio
import mmap
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import torch

from slora.common.hcache import HCacheWorkspace, HiddenStateBank
from slora.common.prefix_modes import ATTENTIONSTORE, HCACHE


class HCacheStorageTests(unittest.TestCase):
    def test_router_reserves_worker_workspace_once_and_shares_full_prefix(self):
        from slora.server.input_params import InputParams
        from slora.server.router.manager import RouterManager

        directory = "dummy-lora-7b-rank-16-0"
        length = 37
        config = dict(hidden_size=1024, num_hidden_layers=3)
        limits = dict(max_req_total_len=96, max_total_token_num=512, pool_size_lora=0, batch_max_tokens=4,
                      running_max_req_size=8, swap=True, prefetch=False, prefetch_size=0, scheduler="online",
                      profile=False, batch_num_adapters=None, enable_abort=False, dummy=True, no_lora_compute=False,
                      no_lora_swap=False, no_kernel=False, no_mem_pool=False, bmm=False, no_lora=False,
                      fair_weights=[], enable_lowra=True, lowra_shared_prefix_len=length)
        self.assertEqual(InputParams(**limits, lowra_prefix_mode=HCACHE, cpu_prefix_pool_gb=0,
                                     prefix_ssd_dir="ssd").cpu_prefix_pool_gb, 0)
        for mode, ssd_dir in [(HCACHE, None), (ATTENTIONSTORE, "ssd")]:
            with self.assertRaisesRegex(ValueError, "cap"):
                InputParams(**limits, lowra_prefix_mode=mode, cpu_prefix_pool_gb=0, prefix_ssd_dir=ssd_dir)
        for mode, reserved in [(HCACHE, HCacheWorkspace(length, 1024, 3, 16).pool_slots), (ATTENTIONSTORE, 0)]:
            with self.subTest(mode=mode), patch.object(RouterManager, "_init_transport"), patch(
                    "slora.server.router.manager.get_model_config", return_value=config):
                params = InputParams(**limits, lowra_prefix_mode=mode)
                router = RouterManager("model", [directory], "HF", 1, 2, 0, 0, [0], params)
                self.assertEqual(params.lowra_original_total_token_num, 512)
                self.assertEqual(params.lowra_static_token_num, reserved)
                client = AsyncMock()
                with patch("slora.server.router.manager.start_model_process", return_value=client):
                    asyncio.run(router.wait_to_model_ready())
                self.assertEqual(client.init_model.await_args.args[4], 512 - reserved)
                self.assertEqual(router.req_queue.max_total_tokens, 512 - reserved)
                req = SimpleNamespace(adapter_dir=directory, input_len=2, output_ids=[])
                admission = router.req_queue.plan([], [req, req], router.lora_ranks)
                self.assertTrue(admission.fits)
                self.assertEqual(admission.prefill_tokens, 4)
                self.assertEqual(admission.required_slots, 4 + 2 + 4 * 16 + length)

    def test_workspace_budget_and_distinct_aligned_ssd_sources(self):
        plan = HCacheWorkspace(37, 128, 3, 16)
        slot_bytes = 4 * plan.layers * plan.hidden_size
        self.assertEqual(plan.hidden_bytes, 2 * 37 * 128 * 2)
        self.assertLessEqual(plan.gpu_bytes, plan.pool_slots * slot_bytes)
        self.assertGreater(plan.gpu_bytes, (plan.pool_slots - 1) * slot_bytes)
        prefix = tuple(range(37))
        entry_bytes = 37 * 128 * 2 * 3
        with self.assertRaisesRegex(ValueError, "DRAM fits 1 of 3"):
            HiddenStateBank(prefix, "abc", plan, byte_cap=entry_bytes)
        with tempfile.TemporaryDirectory() as directory:
            bank = HiddenStateBank(prefix, "abc", plan, byte_cap=entry_bytes, ssd_dir=directory)
            with bank.file:
                def prefill(dirs, ids, slots, *, capture_hidden):
                    self.assertEqual(tuple(ids), prefix)
                    for layer in range(3):
                        capture_hidden(layer, torch.full(bank.shape, ord(dirs[0]) + layer, dtype=torch.float16))

                for name in "abc":
                    bank.capture_prefix(name, prefill)
                bank.finish_capture()
                self.assertEqual(set(bank.entries), {"a"})
                self.assertEqual(os.fstat(bank.file.fileno()).st_size, 2 * 3 * bank.stride)
                storage = torch.empty(bank.stride + mmap.PAGESIZE, dtype=torch.uint8)
                slab = storage.narrow(0, -storage.data_ptr() % mmap.PAGESIZE, bank.stride)
                for name in "bcab":
                    for layer in range(3):
                        self.assertTrue((bank.read_layer(name, layer, slab) == ord(name) + layer).all())
                self.assertEqual(bank.read_bytes, 9 * bank.stride)

    def test_capture_spills_when_live_host_memory_falls(self):
        plan = HCacheWorkspace(17, 128, 1, 16)
        with tempfile.TemporaryDirectory() as directory, patch(
                "slora.common.hcache.HostPrefixBank.available_host_bytes", side_effect=[10**6, 10**6, 0]):
            bank = HiddenStateBank(range(17), ["a", "b"], plan, ssd_dir=directory)
            self.assertIsNone(bank.file)

            def capture(dirs, ids, slots, *, capture_hidden):
                capture_hidden(0, torch.full(bank.shape, ord(dirs[0]), dtype=torch.float16))

            bank.capture_prefix("a", capture)
            bank.capture_prefix("b", capture)
            with bank.file:
                bank.finish_capture()
                self.assertEqual(set(bank.entries), {"a"})
                self.assertEqual(bank.spill_indices, {"b": 0})

    def test_shared_ssd_keeps_one_extent_and_reads_it_for_each_cold_adapter(self):
        plan = HCacheWorkspace(37, 128, 3, 32)
        entry_bytes = plan.prefix_len * plan.hidden_size * plan.layers * 2
        with tempfile.TemporaryDirectory() as directory, patch(
                "slora.common.hcache.HostPrefixBank.available_host_bytes", side_effect=[10**6, 10**6, 0]):
            bank = HiddenStateBank(range(37), "abcd", plan, byte_cap=2 * entry_bytes,
                                   ssd_dir=directory, share_ssd=True)
            captured = []

            def prefill(dirs, ids, slots, *, capture_hidden):
                captured.extend(dirs)
                for layer in range(plan.layers):
                    capture_hidden(layer, torch.full(bank.shape, ord(dirs[0]) + layer, dtype=torch.float16))

            with bank.file:
                for name in bank.directories:
                    bank.capture_prefix(name, prefill)
                bank.finish_capture()
                self.assertEqual(captured, ["a", "b"])
                self.assertEqual(set(bank.entries), {"a"})
                self.assertEqual(bank.spill_indices, {"b": 0, "c": 0, "d": 0})
                self.assertEqual(bank.ssd_physical_entries, 1)
                self.assertEqual(os.fstat(bank.file.fileno()).st_size, plan.layers * bank.stride)
                storage = torch.empty(bank.stride + mmap.PAGESIZE, dtype=torch.uint8)
                slab = storage.narrow(0, -storage.data_ptr() % mmap.PAGESIZE, bank.stride)
                for name in "abcd":
                    expected = ord("a" if name == "a" else "b")
                    for layer in range(plan.layers):
                        self.assertTrue((bank.read_layer(name, layer, slab) == expected + layer).all())
                self.assertEqual(bank.read_bytes, 3 * plan.layers * bank.stride)


@unittest.skipUnless(torch.cuda.is_available(), "HCache restoration requires CUDA")
class HCacheServingTests(unittest.TestCase):
    def test_mixed_source_restore_reuse_failure_and_full_prefill_oracle(self):
        from slora.common.full_reprefill import FullPrefixKVCache, FullReprefillRuntime
        from slora.models.peft.layer_weights.lora_layer_weight import LoraLayerWeight
        from slora.server.router.model_infer.model_rpc import ModelRpcServer
        from slora.utils.model_utils import get_model_config

        torch.manual_seed(713)
        model = "huggyllama/llama-7b"
        config = dict(get_model_config(model, dummy=True), hidden_size=1024, num_attention_heads=8,
                      num_hidden_layers=3, intermediate_size=2048, vocab_size=256)
        ranks = [8, 16, 32]
        dirs = [f"dummy-lora-7b-rank-{r}-{i}" for i, r in enumerate(ranks)]
        length = 37
        entry_bytes = length * 1024 * 2 * 3
        host_weights = sum(ranks) * 1024 * 3 * 16 * 2
        requests = [dict(request_id=str(i), adapter_dir=d, input_id=[5, 6, 7], output_len=3,
                         prefix_input_ids=[10] * length, sampling_param={})
                    for i, d in enumerate([*dirs, dirs[0]])]
        pack = LoraLayerWeight._pack_host_weights

        def pack_nonzero(layer, packed_host=None):
            # Make a missing LoRA delta, wrong scale or wrong adapter visible in FP16.
            for proj in "qkvo":
                for side in "AB":
                    getattr(layer, f"{proj}_lora_{side}_home").mul_(128)
            pack(layer, packed_host)

        # Exercise scatter, RoPE positions and a short final tile on a small model.
        tile_rows = patch.object(HCacheWorkspace, "projection_rows", new_callable=PropertyMock, return_value=16)
        tile_rows.start()
        self.addCleanup(tile_rows.stop)
        with tempfile.TemporaryDirectory() as directory:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group("nccl", init_method=f"file://{directory}/rdzv",
                                                     rank=0, world_size=1)
                self.addCleanup(torch.distributed.destroy_process_group)
            params = SimpleNamespace(lowra_prefix_mode=HCACHE, enable_lowra=True, bmm=False, no_kernel=False,
                                     no_lora=False, scheduler="online", no_lora_compute=False, no_lora_swap=False,
                                     dummy=True, swap=True, pool_size_lora=0, no_mem_pool=False, max_req_total_len=96,
                                     lowra_shared_prefix_len=length, cpu_prefix_token_id=10,
                                     cpu_prefix_pool_gb=None, prefix_ssd_dir=directory)
            server = ModelRpcServer()
            with patch("torch.distributed.init_process_group"), patch.object(
                    LoraLayerWeight, "_pack_host_weights", pack_nonzero), patch(
                    "slora.common.basemodel.basemodel.get_config_json", return_value=config), patch(
                    "slora.server.router.model_infer.model_rpc.get_model_config", return_value=config), patch(
                    "slora.common.ssd_prefix.RESIDENT_BYTES", host_weights + entry_bytes):
                server.exposed_init_model(0, 1, model, dirs, 640, "HF", [], params, None)
            cache, runtime = server.lowra_prefix_cache, server.lowra_runtime
            self.addCleanup(cache.bank.file.close)
            self.assertEqual(runtime.mode, HCACHE)
            self.assertEqual(len(cache.bank.entries), 1)
            self.assertEqual(tuple(cache.hidden.shape), (2, length, 1024))
            workspace = (cache.hidden, cache.output, cache.low_rank, cache.weights)
            self.assertEqual(sum(t.numel() * t.element_size() for t in workspace), cache.plan.gpu_bytes)
            server.exposed_load_adapters(dirs)
            pool = server.model.mem_manager
            held = pool.alloc(2 * length)
            pool.free(held[::2])  # Force noncontiguous final prefix slots for the first adapter.
            free = pool.can_use_mem_size
            read_layer = cache.bank.read_layer

            def fail_third(name, layer, slab):
                if name == dirs[1] and layer == 2:
                    raise OSError("injected SSD failure")
                return read_layer(name, layer, slab)

            with patch.object(cache.bank, "read_layer", side_effect=fail_third), self.assertRaisesRegex(OSError, "injected"):
                server.exposed_add_batch("failed", requests, "fp16")
            self.assertFalse(cache.entries)
            self.assertEqual(pool.can_use_mem_size, free)
            self.assertEqual(cache.access_stats()["prefix_ssd_payload_bytes"], 2 * cache.bank.layer_bytes)
            cache.reset_access_stats()
            with self.assertRaisesRegex(ValueError, "prefix token IDs"):
                server.exposed_add_batch("wrong", [dict(requests[0], prefix_input_ids=[11] * length)], "fp16")
            self.assertEqual(pool.can_use_mem_size, free)

            def run(name):
                logits = []

                def sample(x, batch):
                    logits.append(x.detach().cpu())
                    return x.max(dim=1).indices, torch.ones(len(batch), device=x.device)

                with patch("slora.server.router.model_infer.model_rpc.sample", side_effect=sample):
                    server.exposed_add_batch(name, requests, "fp16")
                    result = {d: [buf[entry.prefix_indices].cpu() for buf in (*pool.key_buffer, *pool.value_buffer)]
                              for d, entry in server.lowra_prefix_cache.entries.items()}
                    server.exposed_prefill_batch(name)
                    server.exposed_decode_batch(name)
                    server.exposed_remove_batch(name)
                return result, logits

            # Make layer 0 slow enough to observe the real layer 1 DMA on the other stream.
            # Prime the first projection before timing via the preceding failure/retry case.
            begin, end, next_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            first_adapter = True
            project = cache._project_layer

            def timed_project(layer, *args):
                nonlocal first_adapter
                if first_adapter and layer == 0:
                    begin.record()
                    torch.cuda._sleep(100_000_000)
                    project(layer, *args)
                    end.record()
                else:
                    if first_adapter:
                        next_ready.record(cache.copy_stream)
                        first_adapter = False
                    project(layer, *args)

            def timed_read(name, layer, slab):
                if first_adapter and layer == 1:
                    begin.synchronize()
                return read_layer(name, layer, slab)

            with patch.object(cache, "_project_layer", side_effect=timed_project), patch.object(
                    cache.bank, "read_layer", side_effect=timed_read):
                actual, logits = run("cold")
            self.assertGreaterEqual(begin.elapsed_time(next_ready), 0)
            self.assertLess(begin.elapsed_time(next_ready), begin.elapsed_time(end))
            run("hit")
            stats = cache.access_stats()
            self.assertEqual((stats["prefix_h2d_loads"], stats["prefix_h2d_bytes"]), (3, 3 * entry_bytes))
            self.assertEqual(stats["prefix_ssd_read_bytes"], 2 * 3 * cache.bank.stride)
            self.assertEqual(stats["prefix_prefill_tokens"], 0)
            cache.evict_many(dirs)
            oracle = FullPrefixKVCache(length, pool)
            server.lowra_prefix_cache = oracle
            server.lowra_runtime = FullReprefillRuntime(length, pool, oracle)
            expected, reference_logits = run("oracle")
            for d in dirs:
                for got, want in zip(actual[d], expected[d]):
                    # Dense LoRA GEMMs and paged BGMV use different FP16 reductions.
                    torch.testing.assert_close(got, want, atol=1e-6, rtol=0.003)
                    self.assertLess((got.float() - want).norm() / want.float().norm(), torch.finfo(got.dtype).eps)
            for got, want in zip(logits, reference_logits):
                torch.testing.assert_close(got, want, atol=2e-7, rtol=0.003)
                self.assertTrue(torch.equal(got.argmax(dim=1), want.argmax(dim=1)))
            oracle.evict_many(dirs)
            server.lowra_prefix_cache, server.lowra_runtime = cache, runtime
            run("reload")
            pool.free(held[1::2])
            reset = server.exposed_reset_lowra_runtime()
            self.assertEqual(reset["free_slots_after"], reset["total_slots"])
            self.assertEqual(reset["prefix_access_before"]["prefix_h2d_loads"], 6)
            self.assertEqual(cache.access_stats()["prefix_h2d_loads"], 0)
