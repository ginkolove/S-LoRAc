import fcntl
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from slora.common.attentionstore import AttentionStoreCache, AttentionStoreRuntime
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import ATTENTIONSTORE, IMPRESS
from slora.common.prefix_source_cache import HostPrefixBank


class SharedSSDTests(unittest.TestCase):
    def make_bank(self, mode, device, resident=1):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        pool = MemoryAllocator(48, 48, torch.float16, 1, 512, 3, device=device)
        prefix = [10] * 20
        entry_bytes = len(prefix) * 2 * 512 * 2 * 3
        bank = HostPrefixBank(pool, prefix, "abc", byte_cap=resident * entry_bytes,
                              ssd_dir=directory.name, mode=mode, impress_read_percent=60)
        if bank.ssd is not None:
            self.addCleanup(bank.ssd.file.close)
        for layer, pair in enumerate(zip(pool.key_buffer, pool.value_buffer)):
            for side, dst in enumerate(pair):
                dst.copy_(torch.arange(48, device=device)[:, None, None] + layer * 100 + side * 40)
        for index, name in enumerate(bank.capture_directories()):
            bank.capture(name, torch.arange(20, device=device) + index * 2)
        return bank, pool

    def test_physical_file_and_repeated_direct_reads(self):
        for mode, tokens in ((IMPRESS, 12), (ATTENTIONSTORE, 20)):
            with self.subTest(mode=mode):
                with patch("slora.common.prefix_source_cache.STAGING_BYTES", 2 * (20 + tokens) * 1024):
                    bank, _ = self.make_bank(mode, "cpu")
                self.assertEqual(set(bank.entries), {"a"})
                self.assertEqual(bank.source_for, {"a": "a", "b": "b", "c": "b"})
                self.assertEqual(os.fstat(bank.ssd.file.fileno()).st_size, bank.entry_bytes)
                self.assertTrue(fcntl.fcntl(bank.ssd.file, fcntl.F_GETFL) & os.O_DIRECT)
                # One pair fits. The ring must wrap and reread for the other logical adapter.
                reads = bank.ssd.prefetch(2, tokens)
                for layer in range(3):
                    expected = bank.entries["a"][layer]
                    for _ in "bc":
                        for got, hot in zip(next(reads), expected):
                            torch.testing.assert_close(got, hot[:tokens] + 2, atol=0, rtol=0)
                self.assertEqual(list(reads), [])
                self.assertEqual(bank.ssd.read_bytes, 2 * bank.transfer_bytes)

    def test_zero_or_all_resident(self):
        all_hot, _ = self.make_bank(ATTENTIONSTORE, "cpu", resident=3)
        self.assertIsNone(all_hot.ssd)
        self.assertEqual(set(all_hot.entries), set("abc"))
        all_cold, _ = self.make_bank(ATTENTIONSTORE, "cpu", resident=0)
        self.assertEqual(all_cold.entries, {})
        self.assertEqual(list(all_cold.capture_directories()), ["a"])
        self.assertEqual(all_cold.source_for, dict.fromkeys("abc", "a"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the layer upload")
    def test_gpu_slots_mask_decode_reuse_and_reread_after_eviction(self):
        for mode in (ATTENTIONSTORE, IMPRESS):
            with self.subTest(mode=mode):
                bank, pool = self.make_bank(mode, "cuda")
                cache = AttentionStoreCache(20, pool, bank)
                self.addCleanup(cache.executor.shutdown)
                runtime = AttentionStoreRuntime(20, pool, cache)
                padded = bank.impress_order
                originals = [dst.clone() for dst in pool.key_buffer + pool.value_buffer]
                held = pool.alloc(16)
                pool.free(held[::2])
                def acquire(names):
                    return cache.acquire_many([dict(adapter_dir=d, prefix_input_ids=bank.prefix_ids)
                                               for d in names], None)

                slots = acquire("bbc")
                self.assertEqual(torch.cat(list(slots.values())).unique().numel(), 40)
                frame = runtime.prepare("bbc")
                for layer in range(3):
                    frame.before_attention(layer)
                    for dst, original in ((pool.key_buffer[layer], originals[layer]),
                                          (pool.value_buffer[layer], originals[3 + layer])):
                        expected = original[2:22].clone()
                        if padded is not None:
                            expected[padded[bank.transfer_tokens:]] = 0
                        for ids in slots.values():
                            torch.testing.assert_close(dst[ids], expected, atol=0, rtol=0)
                frame.finish()
                runtime.prepare("bbc").finish()
                cache.release_many("bbc")
                acquire("b")
                runtime.prepare("b").finish()
                cache.release_many("b")
                self.assertEqual(cache.access_stats()["prefix_ssd_loads"], 2)
                cache.evict("b")
                acquire("b")
                runtime.prepare("b").finish()
                stats = cache.access_stats()
                self.assertEqual(stats["prefix_ssd_read_bytes"], 3 * bank.transfer_bytes)
                self.assertEqual(stats["prefix_h2d_bytes"], 3 * bank.transfer_bytes)
                self.assertEqual(stats["prefix_ssd_loads"], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for model initialization and forward")
    def test_serving_entry_point_with_mixed_dram_and_ssd_prefixes(self):
        from slora.server.router.model_infer.model_rpc import ModelRpcServer
        from slora.utils.model_utils import get_model_config

        model = "huggyllama/llama-7b"
        config = dict(get_model_config(model, dummy=True), hidden_size=1024, num_attention_heads=8,
                      num_hidden_layers=3, intermediate_size=2048, vocab_size=256)
        dirs = [f"dummy-lora-7b-rank-16-{i}" for i in range(3)]
        entry_bytes = 20 * 3 * 4 * 1024
        weight_bytes = 2 * len(dirs) * 16 * 3 * 1024 * 16
        with tempfile.TemporaryDirectory() as directory:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group("nccl", init_method=f"file://{directory}/rdzv", rank=0, world_size=1)
                self.addCleanup(torch.distributed.destroy_process_group)
            for mode in (ATTENTIONSTORE, IMPRESS):
                with self.subTest(mode=mode):
                    params = SimpleNamespace(lowra_prefix_mode=mode, enable_lowra=True, bmm=False, no_kernel=False,
                                             no_lora=False, scheduler="online", no_lora_compute=False,
                                             no_lora_swap=False, dummy=True, swap=True, pool_size_lora=0,
                                             no_mem_pool=False, max_req_total_len=64, lowra_shared_prefix_len=20,
                                             cpu_prefix_token_id=10, cpu_prefix_pool_gb=None, prefix_ssd_dir=directory,
                                             impress_read_percent=60)
                    server = ModelRpcServer()
                    with patch("torch.distributed.init_process_group"), patch(
                            "slora.common.basemodel.basemodel.get_config_json", return_value=config), patch(
                            "slora.server.router.model_infer.model_rpc.get_model_config", return_value=config), patch(
                            "slora.common.ssd_prefix.RESIDENT_BYTES", weight_bytes + entry_bytes):
                        server.exposed_init_model(0, 1, model, dirs, 512, "HF", [], params, None)
                    cache = server.lowra_prefix_cache
                    self.addCleanup(cache.executor.shutdown)
                    self.addCleanup(cache.bank.ssd.file.close)
                    self.assertEqual(cache.bank.byte_cap, entry_bytes)
                    server.exposed_load_adapters(dirs)
                    requests = [dict(request_id=d, adapter_dir=d, input_id=[9, 10, 11], output_len=3,
                                     prefix_input_ids=[10] * 20, sampling_param={}) for d in dirs]
                    server.exposed_add_batch("mixed", requests, "fp16")
                    server.exposed_prefill_batch("mixed")
                    server.exposed_decode_batch("mixed")
                    server.exposed_remove_batch("mixed")
                    stats = server.exposed_reset_lowra_runtime()["prefix_access_before"]
                    self.assertEqual((stats["host_prefix_entries"], stats["ssd_logical_entries"],
                                      stats["ssd_physical_entries"], stats["prefix_ssd_loads"]), (1, 2, 1, 2))
                    self.assertEqual(stats["prefix_ssd_read_bytes"], 2 * cache.bank.transfer_bytes)
                    self.assertEqual(stats["prefix_h2d_bytes"], 3 * cache.bank.transfer_bytes)
