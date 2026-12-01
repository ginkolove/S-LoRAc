"""Cold layer-serial serving, compressed page ownership, and admission."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import LAYER_SERIAL, LAYER_SERIAL_BINGXING, V1CACHE_JENGA2, mini_kv_slots
from slora.server.router.lowra_fifo_req_queue import LowRAFIFOReqQueue
from slora.server.router.model_infer.infer_adapter import LayerSerialBingxingAdapter
from slora.server.router.online_req_queue import OnlineReqQueue
from test_online_scheduler import request


class LayerSerialBingxingTests(unittest.TestCase):
    def test_admission_charges_all_active_mini_pages_once_on_both_schedulers(self):
        ranks = {"a": 3, "b": 7}
        reqs = [request("r0", "a"), request("r1", "a"), request("r2", "b")]
        # 18 private, 40 weights, ceil(2*17/3)=12 workspace, ceil(51/32)+ceil(119/32)=6 MiniKV.
        online = OnlineReqQueue(76, 128, 3, 17, LAYER_SERIAL_BINGXING, layer_num=3, mini_slot_width=32)
        self.assertEqual(online.plan([], reqs, ranks).required_slots, 76)
        self.assertTrue(online.plan([], reqs, ranks).fits)
        online.max_total_tokens -= 1
        self.assertFalse(online.plan([], reqs, ranks).fits)
        self.assertEqual(online.plan(reqs, [], ranks).required_slots, 73)

        def fifo_fits(mode, budget):
            queue = LowRAFIFOReqQueue(budget, 128, 3, 17, mode, layer_num=3, mini_slot_width=32)
            queue.waiting_req_list = list(reqs)
            batch = queue.generate_new_batch(None, ranks)
            return len(batch.reqs) if batch else 0

        baseline = next(b for b in range(64, 225) if fifo_fits(LAYER_SERIAL, b) == 3)
        self.assertLess(fifo_fits(LAYER_SERIAL_BINGXING, baseline + 5), 3)
        self.assertEqual(fifo_fits(LAYER_SERIAL_BINGXING, baseline + 6), 3)

    def test_failed_weight_reservation_rolls_back_mini_and_weight_pages(self):
        pool = MemoryAllocator(34, 34, torch.float16, 1, 32, 3, device="cpu")
        empty = pool.indexes[:0]
        adapter = LayerSerialBingxingAdapter([], empty, empty, empty, empty.float(), pool, {}, {}, 0, None,
                                              layout=V1CACHE_JENGA2, prefix_len=17)
        candidates = [SimpleNamespace(lora_dir=d, r=r, scaling=1.) for d, r in (("a", 3), ("b", 7))]
        with self.assertRaisesRegex(Exception, "no enough pool space"):
            adapter.load_adapters(candidates)
        self.assertEqual(pool.can_use_mem_size, 34)
        self.assertTrue(pool.mem_state.all())
        self.assertFalse(adapter.idx_map or adapter.pending_weights or adapter.mini_pages)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cold_and_warm_logits_match_resident_through_filter_merge_and_reload(self):
        from benchmarks.lowra_layer_profile import build_server
        from slora.server.router.model_infer.post_process import sample

        reference = []
        for mode in (LAYER_SERIAL, LAYER_SERIAL_BINGXING):
            args = SimpleNamespace(seed=42, dummy=True, smoke=True, model_dir="huggyllama/llama-7b",
                adapter_base="dummy-lora-7b-rank-16", mode=mode, prefix_len=257, query_len=22, output_len=7,
                batch_size=3, unique_loras=2, num_adapters=2, rank=16, nonzero_prefix=True)
            server, _, reqs, _ = build_server(args)
            runtime, adapter, pool = server.lowra_runtime, server.infer_adapter, server.model.mem_manager
            a, b = [obj.lora_dir for obj in server.adapters]
            for req, n in zip(reqs, (3, 5, 7)):
                req["input_id"] = [11] * n
            logits = []

            def capture(values, batch):
                logits.append(values.detach().clone())
                return sample(values, batch)

            with patch("slora.server.router.model_infer.model_rpc.sample", side_effect=capture):
                server.exposed_add_batch("old", reqs, "fp16")
                server.exposed_prefill_batch("old")
                if mode == LAYER_SERIAL_BINGXING:
                    self.assertFalse(server.lowra_prefix_cache)
                    self.assertEqual((pool.static_base_slots, pool.base_prefix_slots), (0, 257))
                    self.assertEqual(runtime.cold_uploads, 2)
                    self.assertEqual(pool.peak_workspace_token_equiv, (2 * 257 + 2) // 3)
                    self.assertEqual({d: p.numel() for d, p in adapter.mini_pages.items()}, {a: 5, b: 5})
                    held = adapter.mini_pages[a]
                    first = runtime.transfer_stats()
                server.exposed_decode_batch("old")
                server.exposed_filter_batch("old", ["0", "1"])
                server.exposed_offload_adapters({a, b})
                server.exposed_decode_batch("old")
                if mode == LAYER_SERIAL_BINGXING:
                    self.assertEqual(runtime.transfer_stats(), first)
                    self.assertIs(adapter.mini_pages[a], held)
                server.exposed_filter_batch("old", ["0"])
                available = pool.can_use_mem_size
                server.exposed_offload_adapters({a})
                if mode == LAYER_SERIAL_BINGXING:
                    self.assertEqual(pool.can_use_mem_size - available, 4 * 16 + 5)
                    self.assertEqual(set(adapter.mini_pages), {a})
                server.exposed_load_adapters([a, b])
                # A hot adapter and a reloaded adapter participate in the same prefill.
                mixed = [dict(reqs[i], request_id="new" + str(i), input_id=[12] * 3) for i in (0, 1)]
                server.exposed_add_batch("new", mixed, "fp16")
                server.exposed_prefill_batch("new")
                server.exposed_merge_batch("old", "new")
                server.exposed_decode_batch("old")
                server.exposed_remove_batch("old")
                server.exposed_offload_adapters([])
            if mode == LAYER_SERIAL:
                reference = logits
                continue
            self.assertEqual(len(logits), len(reference))
            for actual, expected in zip(logits, reference):
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)
            self.assertFalse(adapter.mini_pages or adapter.pending_weights or adapter.idx_map)
            self.assertEqual(runtime.cold_uploads, 3)
            self.assertEqual(runtime.mini_h2d_bytes, 3 * 4 * 257 * 16 * pool.layer_num)
            self.assertEqual(runtime.weight_h2d_bytes, 3 * 16 * pool.cell_size * 16 * pool.layer_num)
            self.assertEqual(pool.can_use_mem_size, pool.tot_size - 257)
            stats = server.exposed_reset_lowra_runtime()
            self.assertEqual(stats["free_slots_after"] + stats["base_prefix_slots"], stats["total_slots"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_partial_upload_can_retry_with_fragmented_mixed_rank_inputs(self):
        from slora.common.full_reconstruct import create_prefix_store
        from slora.common.layer_serial_bingxing import LayerSerialBingxingRuntime

        ranks, prefix = {"a": 3, "b": 7}, 17
        pool = MemoryAllocator(200, 200, torch.float16, 1, 32, 3, dynamic_layer_workspace=True)
        store = create_prefix_store(V1CACHE_JENGA2, prefix, ranks, pool)
        holes = pool.alloc(pool.can_use_mem_size)
        pool.free(holes[::2])
        adapter = LayerSerialBingxingAdapter.init(pool, None, prefix_len=prefix, layout=V1CACHE_JENGA2)
        sources = {}
        for directory, rank in ranks.items():
            host = torch.randn(pool.layer_num, 2, 4 * rank, 1, 32).half().pin_memory()
            sources[directory] = host
            adapter.load_adapters([SimpleNamespace(lora_dir=directory, r=rank, scaling=0.5,
                layers=[SimpleNamespace(w_combined_home=layer) for layer in host])])
            store.host_mini[directory].normal_(std=0.02)
            pages = adapter.mini_pages[directory]
            self.assertEqual(pages.numel(), mini_kv_slots(prefix, rank, 32))
            self.assertTrue((pages[1:] - pages[:-1] > 1).all())
        runtime = LayerSerialBingxingRuntime(store, pool)
        available = pool.can_use_mem_size
        frame = runtime.prepare(["b", "a", "a"], adapter)
        with patch.object(store, "upload_mini_layers", side_effect=RuntimeError("injected V failure")):
            with self.assertRaisesRegex(RuntimeError, "injected V failure"):
                frame.before_layer(0)
        frame.finish()
        self.assertEqual(set(adapter.pending_weights), set(ranks))
        self.assertEqual(pool.can_use_mem_size, available)
        frame = runtime.prepare(["b", "a", "a"], adapter)
        for layer in range(pool.layer_num):
            frame.before_layer(layer)
            frame.before_qkv(layer)
            frame.after_attention(layer)
            for row, directory in enumerate(("b", "a")):
                rank = ranks[directory]
                for side, out in enumerate(frame.buffers(layer)):
                    b = sources[directory][layer, 1, side*rank:(side+1)*rank].reshape(32, rank)
                    expected = store.host_mini[directory][layer, side].float() @ b.float().T * 0.5
                    actual = out[frame.prefix_locs[row]].reshape(prefix, 32)
                    torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.002, atol=0.0001)
        frame.finish()
        self.assertFalse(adapter.pending_weights)
        adapter.offload_adapters([])
        pool.free(holes[1::2])
        self.assertEqual(pool.can_use_mem_size, pool.tot_size - prefix)
