import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from slora.common.attentionstore import AttentionStoreCache, AttentionStoreRuntime
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import ATTENTIONSTORE
from slora.common.prefix_source_cache import HostPrefixBank


class AttentionStoreCapacityTests(unittest.TestCase):
    def test_128_logical_adapters_fit_actual_memory_and_optional_cap(self):
        pool = MemoryAllocator(24, 24, torch.float32, 1, 2, 3, device="cpu")
        dirs = list(range(128))

        def bank(cap=None):
            return HostPrefixBank(pool, [10] * 5, dirs, byte_cap=cap, mode=ATTENTIONSTORE)

        # Each full source is 240 bytes. The two staging slabs occupy another 80.
        with patch.object(HostPrefixBank, "available_host_bytes", return_value=650):
            for cap in (None, 2000):
                cache = bank(cap)
                self.assertEqual(cache.physical_dirs, (0, 1))
                self.assertEqual(cache.source_for, {i: i % 2 for i in dirs})
                self.assertEqual(cache.byte_cap, 505)
            self.assertEqual(bank(240).physical_dirs, (0,))
            with self.assertRaisesRegex(ValueError, "cannot fit one complete prefix"):
                bank(239)
        with patch.object(HostPrefixBank, "available_host_bytes", return_value=300):
            with self.assertRaisesRegex(ValueError, "cannot fit one complete prefix"):
                bank()
        with patch.object(HostPrefixBank, "available_host_bytes", return_value=100000):
            self.assertEqual(bank().source_for, {i: i for i in dirs})

    def test_bank_refits_remaining_logical_sources_if_memory_falls_during_capture(self):
        pool = MemoryAllocator(24, 24, torch.float32, 1, 2, 3, device="cpu")
        with patch.object(HostPrefixBank, "available_host_bytes", side_effect=[2000, 1920, 1680, 300]):
            bank = HostPrefixBank(pool, [10] * 5, "abcde", mode=ATTENTIONSTORE)
            self.assertEqual(bank.physical_dirs, tuple("abcde"))
            for d in bank.capture_directories():
                bank.capture(d, torch.arange(5))
        self.assertEqual(bank.physical_dirs, ("a", "b"))
        self.assertEqual(set(bank.entries), {"a", "b"})
        self.assertEqual(bank.source_for, dict(zip("abcde", "ababa")))

    def test_benchmark_passes_the_selected_mode_and_only_an_explicit_cap(self):
        from benchmarks.lowra_saturation_exp import parse_args, server_command
        argv = ["benchmark", "--mode", ATTENTIONSTORE, "--dummy-adapters", "--output-dir", "/tmp/unused"]
        for options in ([], ["--cpu-prefix-pool-gb", "2"]):
            with patch("sys.argv", argv + options):
                command = server_command(parse_args(), Path("/tmp/unused/runtime.jsonl"))
            self.assertEqual(command[command.index("--lowra-prefix-mode") + 1], ATTENTIONSTORE)
            self.assertEqual(command[command.index("--scheduler") + 1], "online")
            self.assertEqual("--cpu-prefix-pool-gb" in command, bool(options))
            self.assertNotIn("--impress-read-percent", command)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for AttentionStore transfers")
class AttentionStoreTransferTests(unittest.TestCase):
    def setUp(self):
        self.pool = MemoryAllocator(35, 35, torch.float32, 1, 2, 3)
        self.prefix = [10] * 5
        bank = HostPrefixBank(self.pool, self.prefix, "abc", byte_cap=480, mode=ATTENTIONSTORE)
        for i, buf in enumerate(self.pool.key_buffer + self.pool.value_buffer):
            buf.copy_(torch.arange(buf.numel(), device=buf.device).view_as(buf) + i * 100)
        for i, d in enumerate(bank.physical_dirs):
            bank.capture(d, torch.arange(5, device="cuda") + i * 5)
        for buf in self.pool.key_buffer + self.pool.value_buffer:
            buf.fill_(-1)
        # Force partial staging chunks even for this small fixture.
        bank.staging_rows = 3
        self.bank = bank
        self.cache = AttentionStoreCache(5, self.pool, bank)
        self.runtime = AttentionStoreRuntime(5, self.pool, self.cache)
        self.assertEqual(self.runtime.mode, ATTENTIONSTORE)
        self.addCleanup(self.cache.executor.shutdown)

    def acquire(self, dirs):
        return self.cache.acquire_many([dict(adapter_dir=d, prefix_input_ids=self.prefix)
                                        for d in dirs], None)

    def check_layer(self, locations, layer):
        for d, slots in locations.items():
            pair = self.bank.entries[self.bank.source_for[d]][layer]
            for source, dest in zip(pair, (self.pool.key_buffer[layer], self.pool.value_buffer[layer])):
                torch.testing.assert_close(dest[slots].cpu(), source, rtol=0, atol=0)

    def test_per_layer_visibility_and_distinct_gpu_entries_for_aliased_sources(self):
        held = self.pool.alloc(20)
        self.pool.free(held[::2])
        reached_second, proceed = threading.Event(), threading.Event()
        copy_tensor = self.cache._copy_tensor

        def copy(src, dst, chunks):
            if dst is self.pool.key_buffer[1]:
                reached_second.set()
                if not proceed.wait(10):
                    raise TimeoutError("layer 0 stalled waiting for a later layer")
            copy_tensor(src, dst, chunks)

        with patch.object(self.cache, "_copy_tensor", side_effect=copy):
            slots = self.acquire("aacb")
            frame = self.runtime.prepare("aacb")
            try:
                self.assertTrue(reached_second.wait(10))
                self.assertEqual(len(torch.cat(list(slots.values())).unique()), 15)
                self.assertEqual(slots["a"].tolist(), [0, 2, 4, 6, 8])
                self.assertEqual(slots["c"].tolist(), [10, 12, 14, 16, 18])
                self.assertEqual(frame.prefix_request_ids.tolist(), [0, 0, 1, 2])
                self.assertTrue(torch.equal(self.acquire("c")["c"], slots["c"]))
                frame.before_attention(0)
                self.check_layer(slots, 0)
            finally:
                proceed.set()
            for layer in (1, 2):
                frame.before_attention(layer)
                self.check_layer(slots, layer)
            frame.finish()
            frame.finish()

        self.assertFalse(self.cache.pending)
        self.runtime.prepare("abc").finish()  # decode
        self.cache.release_many("aacbc")
        self.acquire("a")  # idle hit
        self.runtime.prepare("a").finish()
        self.cache.release_many("a")
        stats = self.cache.access_stats()
        self.assertEqual(stats["host_prefix_entries"], 2)
        self.assertEqual(stats["host_prefix_logical_entries"], 3)
        self.assertEqual(stats["prefix_h2d_loads"], 3)
        self.assertEqual(stats["prefix_h2d_bytes"], self.bank.entry_bytes * 3)
        for buf in self.pool.key_buffer + self.pool.value_buffer:
            self.assertTrue((buf[held[1::2]] == -1).all())

    def test_cancel_before_forward_and_reset_allow_slot_reuse(self):
        from slora.server.router.model_infer.model_rpc import ModelRpcServer

        first = self.acquire("c")["c"]
        self.assertFalse(self.cache.evict("c"))
        with self.assertRaisesRegex(RuntimeError, "active requests"):
            self.cache.clear_metadata_if_inactive()
        self.cache.release_many("c")
        self.assertTrue(self.cache.evict("c"))
        slots = self.acquire("b")
        self.assertTrue(torch.equal(first, slots["b"]))
        self.cache.release_many("b")
        server = ModelRpcServer()
        server.model = SimpleNamespace(mem_manager=self.pool)
        server.lowra_prefix_cache, server.lowra_runtime = self.cache, self.runtime
        stats = server.exposed_reset_lowra_runtime()
        self.assertEqual(stats["prefix_entries_cleared"], 1)
        self.assertEqual(stats["prefix_access_before"]["prefix_h2d_bytes"], self.bank.entry_bytes * 2)
        self.assertEqual(stats["free_slots_after"], self.pool.tot_size)
        self.assertFalse(self.cache.pending)
        for layer in range(3):
            self.check_layer(slots, layer)
        self.assertEqual(self.cache.access_stats()["prefix_h2d_bytes"], 0)

    def test_failed_copy_wakes_consumers_and_can_be_retried_after_eviction(self):
        with patch.object(self.cache, "_copy_tensor", side_effect=RuntimeError("copy failed")):
            self.acquire("ab")
            frame = self.runtime.prepare("a")
            for layer in (0, 2):
                with self.assertRaisesRegex(RuntimeError, "copy failed"):
                    frame.before_attention(layer)
            self.cache.release_many("ab")
            self.assertTrue(self.cache.evict("a"))
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                self.runtime.prepare("b").finish()
            self.assertTrue(self.cache.evict("b"))
        slots = self.acquire("b")
        self.runtime.prepare("b").finish()
        self.check_layer(slots, 2)
        self.assertEqual(self.cache.access_stats()["prefix_h2d_loads"], 1)
