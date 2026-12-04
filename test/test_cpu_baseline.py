"""CPU-resident MiniKV admission, slot lifetimes and reconstruction from fragmented slots."""

import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import torch

from slora.common.full_reconstruct import (
    FullReconstructPrefixKVCache, create_full_reconstruct_runtime, create_prefix_store,
)
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import (
    CPU_BASELINE, CPU_FULL_UPLOAD_LAYOUTS, CPU_ZERO, FULL_RECONSTRUCT, TOKEN_ROW_MINI_LAYOUTS, TOPPINGS,
    PACKED_V1CACHE_LAYOUTS, POOLED_MINI_LAYOUTS, TOPPINGS_LAYOUTS, TOPPINGS_ONE,
    DEFAULT_FULLPREFIX_BUFFER_LAYERS, DYNAMIC_BASE_LAYOUTS, FULLPREFIX_V0, V1CACHE_JENGA,
    V1CACHE_JENGA1, V1CACHE_JENGA2, mini_kv_slots,
)
from slora.server.router.full_reprefill_req_queue import FullReprefillReqQueue
from slora.server.router.model_infer.infer_adapter import StreamedInferAdapter
from slora.server.router.online_req_queue import OnlineReqQueue
from test_full_reprefill import request


class CpuBaselineTests(unittest.TestCase):
    def test_benchmark_forwards_sequential_layout(self):
        from benchmarks.lowra_saturation_exp import parse_args, server_command
        for layout in CPU_FULL_UPLOAD_LAYOUTS:
            with patch("sys.argv", ["bench", "--mode", FULL_RECONSTRUCT, "--output-dir", "/tmp/unused",
                                    "--full-reconstruct-layout", layout]):
                command = server_command(parse_args(), Path("/tmp/stats"))
            self.assertEqual(command[command.index("--full-reconstruct-layout") + 1], layout)
            self.assertNotIn("--streamed-kv-b-first", command)

    def test_both_schedulers_charge_distinct_cold_minis_only_during_build(self):
        self.assertEqual([mini_kv_slots(10000, r, 5120) for r in (16, 32, 64, 128)], [32, 63, 125, 250])
        ranks = {"a": 64, "b": 16}
        for Queue in (OnlineReqQueue, FullReprefillReqQueue):
            opts = dict(prefix_mode=FULL_RECONSTRUCT) if Queue is OnlineReqQueue else {}
            queue = Queue(10381, 50000, 10, prefix_len=10000, mini_slot_width=5120, **opts)
            requests = [request("a", str(i), query=1, output=1) for i in range(2)]
            queue.waiting_req_list = requests[:]
            queue.max_total_tokens -= 1
            self.assertIsNone(queue.generate_new_batch(None, ranks))
            queue.max_total_tokens += 1
            self.assertEqual(queue.generate_new_batch(None, ranks).reqs, requests)
            queue.update_prefix_cache_state(dict(cached_lora_dirs=["a"], inactive_lora_dirs=["a"]))
            queue.max_total_tokens = 10260
            queue.waiting_req_list = requests[:]
            self.assertEqual(queue.generate_new_batch(None, ranks).reqs, requests)

        # One live request owns 10 private KV rows (last sampled token is pending).
        queue = OnlineReqQueue(30000, 50000, 10, 10000, FULL_RECONSTRUCT, mini_slot_width=5120)
        queue.update_prefix_cache_state(dict(cached_lora_dirs=["a"]))
        running = request("a", "live", query=7)
        running.output_ids = [1] * 4
        self.assertEqual(queue.plan([running], [request("b", "new")], ranks).required_slots,
                         20000 + 4 * 80 + 10 + 32)
        self.assertEqual(queue.plan([], [request("a", "large", query=500)], ranks).required_slots,
                         10000 + 256 + 501)

    def test_cpu_zero_requires_inputs_outputs_weights_and_private_kv_together(self):
        for layout in TOKEN_ROW_MINI_LAYOUTS:
            with self.subTest(layout=layout):
                self._check_full_mini_admission(layout)

    def _check_full_mini_admission(self, layout):
        prefix, width = 10000, 5120
        ranks = {"a": 64, "b": 64}
        self.assertEqual(mini_kv_slots(prefix, 64, width, layout), prefix)
        with self.assertRaisesRegex(ValueError, "exceeds KV slot width"):
            mini_kv_slots(prefix, width + 1, width, layout)
        for Queue in (OnlineReqQueue, FullReprefillReqQueue):
            opts = dict(prefix_mode=FULL_RECONSTRUCT) if Queue is OnlineReqQueue else {}
            queue = Queue(0, 50000, 10, prefix_len=prefix, mini_slot_width=width,
                          full_reconstruct_layout=layout, **opts)
            for cached, dirs, required in (
                ([], ["a"], 20265), ([], ["a", "a"], 20274), ([], ["a", "b"], 40530),
                (["a"], ["a"], 10265), (["a"], ["a", "b"], 30530),
            ):
                with self.subTest(queue=Queue.__name__, cached=cached, dirs=dirs):
                    queue.update_prefix_cache_state(dict(cached_lora_dirs=cached))
                    reqs = [request(d, str(i), query=8, output=1) for i, d in enumerate(dirs)]
                    queue.max_total_tokens = required - 1
                    queue.waiting_req_list = reqs[:]
                    partial = queue.generate_new_batch(None, ranks)
                    self.assertEqual(partial.reqs if partial else [], reqs[:-1])
                    queue.max_total_tokens = required
                    queue.waiting_req_list = reqs[:]
                    self.assertEqual(queue.generate_new_batch(None, ranks).reqs, reqs)

    def test_router_assigns_full_physical_pool_and_only_subtracts_base_once(self):
        for layout in POOLED_MINI_LAYOUTS:
            with self.subTest(layout=layout):
                self._check_router_budget(layout)

    def test_fullprefix_depth_reaches_server_and_worker_budget(self):
        from benchmarks.lowra_saturation_exp import parse_args, server_command
        from slora.common.prefix_modes import fullprefix_buffer_slots
        self.assertEqual(fullprefix_buffer_slots(33, 5, 2), 14)
        self.assertEqual(fullprefix_buffer_slots(33, 2, 3), 33)
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                self._check_router_budget(FULLPREFIX_V0, depth)
                with patch("sys.argv", ["bench", "--mode", FULL_RECONSTRUCT, "--output-dir", "/tmp/unused",
                                        "--full-reconstruct-layout", FULLPREFIX_V0, "--fullprefix-buffer-layers", str(depth)]):
                    command = server_command(parse_args(), Path("/tmp/stats"))
                self.assertEqual(command[command.index("--fullprefix-buffer-layers") + 1], str(depth))

    def _check_router_budget(self, layout, depth=DEFAULT_FULLPREFIX_BUFFER_LAYERS):
        from slora.server.input_params import InputParams
        from slora.server.router.manager import RouterManager
        params = InputParams(
            max_req_total_len=12000, max_total_token_num=65000, pool_size_lora=0,
            batch_max_tokens=65000, running_max_req_size=128, swap=False, prefetch=False,
            prefetch_size=0, scheduler="online", profile=False, batch_num_adapters=None,
            enable_abort=False, dummy=True, no_lora_compute=False, no_lora_swap=False,
            no_kernel=False, no_mem_pool=False, bmm=False, no_lora=False, fair_weights=None,
            enable_lowra=True, lowra_shared_prefix_len=10000, lowra_prefix_mode=FULL_RECONSTRUCT,
            full_reconstruct_layout=layout, fullprefix_buffer_layers=depth)
        dirs = [f"dummy-lora-13b-rank-64-{i}" for i in range(128)]
        with patch.object(RouterManager, "_init_transport"):
            router = RouterManager("huggyllama/llama-13b", dirs, "HF", 1, 2, 0, 0, [0], params)
        self.assertTrue(params.swap)
        self.assertEqual(router.req_queue.full_reconstruct_layout, layout)
        charge = depth * 250 if layout == FULLPREFIX_V0 else 10000
        self.assertEqual((router.req_queue.max_total_tokens, router.req_queue.mini_slot_width), (65000 - charge, 5120))
        self.assertEqual(params.lowra_static_token_num, 0 if layout in DYNAMIC_BASE_LAYOUTS else charge)
        worker = SimpleNamespace(init_model=AsyncMock())
        with patch("slora.server.router.manager.start_model_process", new=AsyncMock(return_value=worker)):
            asyncio.run(router.wait_to_model_ready())
        self.assertEqual(worker.init_model.await_args.args[4], 65000 - charge if layout == FULLPREFIX_V0 else 65000)

    def fixture(self, device, layout=CPU_BASELINE, heads=1, fragment_base=False, ranks=None,
                depth=DEFAULT_FULLPREFIX_BUFFER_LAYERS, **runtime_options):
        width, prefix, layers = 32, 33, 3
        ranks = ranks or {"a": 7, "b": 19}  # Rows straddle slot boundaries, each last page has padding.
        pool = MemoryAllocator(520, 520, torch.float16, heads, width // heads, layers, device=device)
        if fragment_base:
            first = pool.alloc(2 * prefix)
            pool.free(first[::2])
            for bank in pool.key_buffer + pool.value_buffer:
                bank.fill_(-17)
        store = create_prefix_store(layout, prefix, ranks, pool, fullprefix_buffer_layers=depth)
        if fragment_base:
            self.assertEqual(pool.static_base_slots, 0)
            torch.testing.assert_close(store.base_slot_ids, first[::2])
            for bank in pool.key_buffer + pool.value_buffer:
                self.assertTrue((bank[store.base_slot_ids] == 0).all())
                self.assertTrue((bank[first[1::2]] == -17).all())
            pool.free(first[1::2])
        self.assertEqual(store.mini_k + store.mini_v, [])
        self.assertEqual(pool.can_use_mem_size, pool.tot_size if layout == FULLPREFIX_V0 else pool.tot_size - prefix)
        for view, bank in zip(store.base_k + store.base_v, pool.key_buffer + pool.value_buffer):
            if layout == FULLPREFIX_V0:
                self.assertEqual(view.device.type, "cpu")
                self.assertEqual(view.is_pinned(), device == "cuda")
            else:
                self.assertEqual(view.data_ptr(), bank.data_ptr())
            if store.base_slot_ids is None:
                view.normal_(std=0.02)
            else:
                values = view.new_empty((prefix, heads, width // heads)).normal_(std=0.02)
                view.index_copy_(0, store.base_slot_ids, values)
        # Force output, adapter and MiniKV allocations through isolated holes.
        occupied = pool.alloc(pool.can_use_mem_size)
        pool.free(occupied[::2])
        empty = pool.indexes[:0]
        infer = StreamedInferAdapter([], empty, empty, empty, pool.key_buffer[0].new_empty(0),
                                     pool, {}, {}, 0, None, layout=layout)
        adapters = {}
        for d, r in ranks.items():
            self.assertEqual(store.host_mini[d].is_pinned(), device == "cuda")
            store.host_mini[d].normal_(std=0.03)
            weights = [torch.randn(2, 4*r, heads, width // heads).mul_(0.02).half() for _ in range(layers)]
            adapters[d] = SimpleNamespace(lora_dir=d, r=r, scaling=0.5, layers=[
                SimpleNamespace(w_combined_home=w.pin_memory() if device == "cuda" else w) for w in weights])
        infer.load_adapters(list(adapters.values()))
        cache = FullReconstructPrefixKVCache(prefix, pool)
        runtime = create_full_reconstruct_runtime(layout, store, pool, cache, **runtime_options)
        return pool, store, infer, cache, runtime, adapters

    def test_all_layers_ready_before_first_kernel_and_failed_build_releases_pages(self):
        pool, store, infer, cache, runtime, adapters = self.fixture("cpu")
        before = pool.mem_state.clone()
        requests = [dict(adapter_dir=d) for d in ("a", "a", "b")]

        def inspect(static, adapter, metadata, layer, *args, mini_slot_ids, first_row):
            self.assertEqual(first_row, 0)
            self.assertEqual(layer, 0)
            self.assertFalse(infer.pending_weights)
            for row, (d, r) in enumerate(store.lora_ranks.items()):
                count = mini_kv_slots(store.prefix_len, r, pool.cell_size)
                ids = mini_slot_ids[row, :count]
                self.assertTrue(torch.all(ids[1:] - ids[:-1] > 1))
                start = infer.a_start[infer.idx_map[d]]
                weight_ids = infer.a_loc[start:start + 4*r]
                for i in range(store.layer_num):
                    for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                        actual = bank[i][ids].flatten()[:store.prefix_len*r]
                        torch.testing.assert_close(actual, store.host_mini[d][i, side].flatten())
                        torch.testing.assert_close(bank[i][weight_ids], adapters[d].layers[i].w_combined_home[side])
            raise RuntimeError("injected reconstruction failure")

        with patch("slora.common.cpu_baseline.reconstruct_prefix_layer", side_effect=inspect):
            with self.assertRaisesRegex(RuntimeError, "injected reconstruction failure"):
                runtime.acquire_many(requests, infer)
        self.assertTrue(torch.equal(pool.mem_state, before))
        self.assertFalse(cache.entries)
        copied = runtime.weight_h2d_bytes
        with patch("slora.common.cpu_baseline.reconstruct_prefix_layer") as kernel:
            runtime.acquire_many(requests, infer)
            self.assertEqual(kernel.call_count, store.layer_num)
            self.assertEqual(cache.entries["a"].ref_count, 2)
            self.assertEqual(runtime.peak_mini_slots, 28)
            self.assertEqual(runtime.weight_h2d_bytes, copied)
            self.assertEqual(pool.can_use_mem_size, int(before.sum()) - 2*store.prefix_len)
            traffic = runtime.transfer_stats()
            runtime.acquire_many(requests, infer)
            self.assertEqual(runtime.transfer_stats(), traffic)
            self.assertEqual(kernel.call_count, store.layer_num)
        base = store.base_k[0].clone()
        pool.free_all()
        self.assertEqual(pool.can_use_mem_size, pool.tot_size - store.prefix_len)
        free = pool.alloc(pool.can_use_mem_size)
        pool.key_buffer[0][free] = 0
        torch.testing.assert_close(store.base_k[0], base)

    def test_mini_capacity_preserves_hits_and_can_reclaim_an_idle_prefix(self):
        pool, store, infer, cache, runtime, _ = self.fixture("cpu")
        a, b = dict(adapter_dir="a"), dict(adapter_dir="b")
        with patch("slora.common.cpu_baseline.reconstruct_prefix_layer"):
            runtime.acquire_many([a], infer)
            cache.release_many(["a"])
            pool.alloc(pool.can_use_mem_size - store.prefix_len - 1)
            before = pool.mem_state.clone()
            # There is room for b's output, but its MiniKV cannot coexist with a.
            with self.assertRaisesRegex(RuntimeError, "temporary MiniKV"):
                runtime.acquire_many([a, b], infer)
            self.assertTrue(torch.equal(before, pool.mem_state))
            self.assertEqual(cache.entries["a"].ref_count, 0)
            self.assertNotIn("b", cache.entries)
            self.assertIn("b", infer.pending_weights)
            runtime.acquire_many([b], infer)
            self.assertEqual(set(cache.entries), {"b"})
            self.assertEqual(pool.can_use_mem_size, store.prefix_len + 1)

    def test_cpu_zero_reserves_one_slot_per_token_and_releases_it_after_the_build(self):
        pool, store, infer, cache, runtime, _ = self.fixture("cpu", CPU_ZERO)
        reqs = [dict(adapter_dir=d, input_id=[1]) for d in ("a", "b", "a")]
        inputs = outputs = len(store.lora_ranks) * store.prefix_len
        private = 2 * len(reqs)
        # Reserve everything except the requested budget, then take one more slot.
        pool.alloc(pool.can_use_mem_size - (inputs + outputs + private))
        one = pool.alloc(1)
        before = pool.mem_state.clone()
        with self.assertRaisesRegex(RuntimeError, "temporary MiniKV"):
            runtime.acquire_many(reqs, infer)
        self.assertTrue(torch.equal(pool.mem_state, before))
        self.assertFalse(cache.entries)
        self.assertEqual(runtime.mini_h2d_bytes, 0)
        pool.free(one)
        for bank in pool.key_buffer + pool.value_buffer:
            bank[pool.mem_state] = -17

        def inspect(static, adapter, metadata, layer, *args, mini_slot_ids, first_row):
            self.assertEqual(first_row, 0)
            self.assertFalse(infer.pending_weights)
            self.assertEqual(pool.can_use_mem_size, private)
            self.assertEqual(mini_slot_ids.shape, (len(store.lora_ranks), store.prefix_len))
            for row, (d, rank) in enumerate(store.lora_ranks.items()):
                ids = mini_slot_ids[row]
                self.assertTrue(torch.all(ids[1:] - ids[:-1] > 1))
                self.assertFalse(torch.isin(ids, cache.entries[d].prefix_indices).any())
                for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                    data = bank[layer][ids].view(store.prefix_len, pool.cell_size)
                    torch.testing.assert_close(data[:, :rank], store.host_mini[d][layer, side])
                    self.assertTrue(torch.all(data[:, rank:] == -17))

        with patch("slora.common.cpu_baseline.reconstruct_prefix_layer", side_effect=inspect) as kernel:
            runtime.acquire_many(reqs, infer)
            self.assertEqual(runtime.peak_mini_slots, inputs)
            self.assertEqual(pool.can_use_mem_size, private + inputs)
            self.assertEqual(cache.entries["a"].ref_count, 2)
            traffic = runtime.transfer_stats()
            runtime.acquire_many(reqs, infer)
            self.assertEqual(runtime.transfer_stats(), traffic)
            self.assertEqual(kernel.call_count, store.layer_num)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for paged MiniKV reconstruction")
    def test_mixed_ranks_rope_cache_hits_and_weight_only_reload(self):
        for layout in POOLED_MINI_LAYOUTS:
            with self.subTest(layout=layout):
                self._check_mixed_ranks(layout)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for staged BaseKV")
    def test_fullprefix_prefetch_depths_and_retry(self):
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                self._check_mixed_ranks(FULLPREFIX_V0, depth=depth)
        self._check_mixed_ranks(FULLPREFIX_V0, depth=2, reconstruction_kernel="auto")
        pool, store, infer, cache, runtime, _ = self.fixture("cuda", FULLPREFIX_V0)
        before = pool.mem_state.clone()
        upload = store.upload_mini_layers

        def fail_after_wrap(directory, runs, pool, layers, sides):
            if layers == (1,) and sides == (1,):
                raise RuntimeError("injected V upload failure")
            return upload(directory, runs, pool, layers, sides)

        requests = [dict(adapter_dir="a", input_id=[1])]
        with patch.object(store, "upload_mini_layers", fail_after_wrap), self.assertRaisesRegex(RuntimeError, "injected"):
            runtime.acquire_many(requests, infer)
        self.assertTrue(torch.equal(pool.mem_state, before))
        self.assertFalse(cache.entries)
        self.assertIn("a", infer.pending_weights)
        runtime.acquire_many(requests, infer)
        self.assertNotIn("a", infer.pending_weights)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for paged BaseKV and RoPE")
    def test_scattered_dynamic_base_survives_reset_and_reconstruction(self):
        for layout in DYNAMIC_BASE_LAYOUTS:
            with self.subTest(layout=layout):
                self._check_mixed_ranks(layout, fragment_base=True, heads=2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for stream dependencies")
    def test_jenga1_copy_order_one_way_waits_and_tail_retry(self):
        from slora.common.lowra_layer_runtime import reconstruct_prefix_layer
        from slora.common.streamed_reconstruct import _AdapterUpload

        pool, store, infer, cache, runtime, _ = self.fixture("cuda", V1CACHE_JENGA1)
        requests = [dict(adapter_dir="b", input_id=[1])]
        before = pool.mem_state.clone()
        mini_upload, weight_blocks = store.upload_mini_layers, _AdapterUpload.blocks
        compute = torch.cuda.current_stream()
        stream_wait = torch.cuda.Stream.wait_event
        steps = []

        def weights(upload, pool, layer, side, begin, end):
            if side == 0:
                kind = "A"
            else:
                kind = "required B" if begin == 0 else "remaining B"
            steps.append((kind, layer))
            yield from weight_blocks(upload, pool, layer, side, begin, end)

        def mini(directory, runs, pool, layers):
            steps.append(("mini", layers[0]))
            return mini_upload(directory, runs, pool, layers)

        def wait(stream, event):
            steps.append(("compute wait" if stream == compute else "copy wait", event))
            return stream_wait(stream, event)

        def reconstruct(static, adapter, metadata, layer, *args, **kwargs):
            steps.append(("compute", layer))
            reconstruct_prefix_layer(static, adapter, metadata, layer, *args, **kwargs)

        def interrupted(upload, pool, layer, side, begin, end):
            if layer == 1 and side == 0:
                raise RuntimeError("interrupted query weight upload")
            yield from weight_blocks(upload, pool, layer, side, begin, end)

        with patch.object(_AdapterUpload, "blocks", interrupted), self.assertRaisesRegex(RuntimeError, "interrupted"):
            runtime.acquire_many(requests, infer)
        self.assertTrue(torch.equal(before, pool.mem_state))
        self.assertFalse(cache.entries)
        self.assertIn("b", infer.pending_weights)
        with patch.object(_AdapterUpload, "blocks", weights), patch.object(store, "upload_mini_layers", mini), \
                patch.object(torch.cuda.Stream, "wait_event", wait), \
                patch("slora.common.cpu_baseline.reconstruct_prefix_layer", reconstruct):
            runtime.acquire_many(requests, infer)
        # One setup wait on copy, one ready wait per layer on compute and a final query-weights join.
        order = [kind if kind.endswith("wait") else (kind, layer) for kind, layer in steps]
        expected = ["copy wait"]
        for layer in range(store.layer_num):
            expected.extend([("required B", layer), ("mini", layer), "compute wait", ("compute", layer)])
        for layer in range(store.layer_num):
            expected.extend([("A", layer), ("remaining B", layer)])
        self.assertEqual(order, expected + ["compute wait"])
        self.assertNotIn("b", infer.pending_weights)
        self.assertEqual(pool.can_use_mem_size, int(before.sum()) - store.prefix_len)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for K/V stream dependencies")
    def test_jenga2_starts_k_before_value_upload_and_retries_a_partial_layer(self):
        for kernel in (None, "auto"):
            with self.subTest(kernel=kernel):
                self._check_jenga2_upload_order(kernel)

    def _check_jenga2_upload_order(self, selected_kernel):
        from slora.common import lowra_layer_runtime as layer_ops
        from slora.common.streamed_reconstruct import _AdapterUpload

        pool, store, infer, cache, runtime, _ = self.fixture("cuda", V1CACHE_JENGA2, reconstruction_kernel=selected_kernel)
        requests = [dict(adapter_dir="b", input_id=[1])]
        rope = torch.ones(store.prefix_len, pool.head_dim // 2, dtype=pool.dtype, device=pool.device)
        store.bind_key_rope(rope, torch.zeros_like(rope))
        before = pool.mem_state.clone()
        upload_mini, blocks = store.upload_mini_layers, _AdapterUpload.blocks
        kernel, fused_k, bounded = (layer_ops.lowra_reconstruct_batched, layer_ops.reconstruct_paged_k_rope,
                                    layer_ops.reconstruct_paged_bounded)
        compute, stream_wait = torch.cuda.current_stream(), torch.cuda.Stream.wait_event
        storage = {tensor.data_ptr(): (name, layer) for name, bank in (("K", pool.key_buffer), ("V", pool.value_buffer))
                   for layer, tensor in enumerate(bank)}
        steps = []

        def weights(upload, pool, layer, side, begin, end):
            self.assertEqual(torch.cuda.current_stream(), runtime.copy_stream)
            r = upload.rank
            name = {(1, 0, r): "B_K", (1, r, 2*r): "B_V", (0, 0, 4*r): "A",
                    (1, 2*r, 4*r): "B_QO"}[side, begin, end]
            steps.append((name, layer))
            yield from blocks(upload, pool, layer, side, begin, end)

        def mini(directory, runs, pool, layers, sides):
            side, = sides
            self.assertEqual(torch.cuda.current_stream(), runtime.copy_stream)
            steps.append((("MiniK", "MiniV")[side], layers[0]))
            return upload_mini(directory, runs, pool, layers, sides)

        def observe(operation):
            def reconstruct(base, mini, b_buffer, out, *args, **kwargs):
                self.assertEqual(torch.cuda.current_stream(), compute)
                bank, layer = storage[out.data_ptr()]
                if selected_kernel is None:
                    self.assertIs(operation, bounded)
                    self.assertIs(kwargs["cos"], store.key_rope_cos if bank == "K" else None)
                else:
                    self.assertIs(operation, fused_k if bank == "K" else kernel)
                steps.append(("K+RoPE" if bank == "K" else "V", layer))
                return operation(base, mini, b_buffer, out, *args, **kwargs)
            return reconstruct

        def wait(stream, event):
            steps.append("compute wait" if stream == compute else "copy wait")
            return stream_wait(stream, event)

        def interrupt_v(upload, pool, layer, side, begin, end):
            if layer == 0 and side == 1 and begin == upload.rank:
                raise RuntimeError("interrupted B_V")
            yield from blocks(upload, pool, layer, side, begin, end)

        with patch.object(_AdapterUpload, "blocks", interrupt_v), self.assertRaisesRegex(RuntimeError, "B_V"):
            runtime.acquire_many(requests, infer)
        self.assertTrue(torch.equal(before, pool.mem_state))
        self.assertFalse(cache.entries)
        self.assertIn("b", infer.pending_weights)
        runtime.reset_transfer_stats()
        with patch.object(store, "upload_mini_layers", mini), patch.object(_AdapterUpload, "blocks", weights), \
                patch.object(layer_ops, "lowra_reconstruct_batched", observe(kernel)), \
                patch.object(layer_ops, "reconstruct_paged_k_rope", observe(fused_k)), \
                patch.object(layer_ops, "reconstruct_paged_bounded", observe(bounded)), \
                patch.object(layer_ops, "rotate_delta_k_add_base", side_effect=AssertionError("unexpected separate RoPE")), \
                patch.object(torch.cuda.Stream, "wait_event", wait):
            runtime.acquire_many(requests, infer)
        expected = ["copy wait"]
        for layer in range(store.layer_num):
            expected.extend([("MiniK", layer), ("B_K", layer), "compute wait", ("K+RoPE", layer),
                             ("MiniV", layer), ("B_V", layer), "compute wait", ("V", layer)])
        for layer in range(store.layer_num):
            expected.extend([("A", layer), ("B_QO", layer)])
        self.assertEqual(steps, expected + ["compute wait"])
        rank = store.lora_ranks["b"]
        self.assertEqual(runtime.mini_h2d_bytes, 4 * rank * store.prefix_len * store.layer_num)
        self.assertEqual(runtime.weight_h2d_bytes, 16 * rank * pool.cell_size * store.layer_num)
        self.assertNotIn("b", infer.pending_weights)
        self.assertEqual(pool.can_use_mem_size, int(before.sum()) - store.prefix_len)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for cold prefix reconstruction")
    def test_small_rank_full_reconstruction_matches_fp32(self):
        from slora.common import lowra_layer_runtime as layer_ops

        for rank in (8, 16):
            for layout in (V1CACHE_JENGA2, FULLPREFIX_V0):
                with self.subTest(rank=rank, layout=layout), patch.object(
                        layer_ops, "reconstruct_paged_bounded", wraps=layer_ops.reconstruct_paged_bounded) as project:
                    self._check_mixed_ranks(layout, ranks={"a": rank, "b": rank},
                                            fragment_base=layout == V1CACHE_JENGA2, reconstruction_rank=rank)
                    self.assertEqual({call.kwargs["tuning_rank"] for call in project.call_args_list}, {rank})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for cold prefix reconstruction")
    def test_jenga2_rank32_tuning_uses_only_misses_and_skips_hits(self):
        from slora.common import lowra_layer_runtime as layer_ops

        pool, store, infer, cache, runtime, _ = self.fixture(
            "cuda", V1CACHE_JENGA2, ranks={"a": 3, "b": 32}, reconstruction_rank=32)
        angles = torch.randn(store.prefix_len, pool.head_dim // 2, device=pool.device)
        store.bind_key_rope(angles.cos().half(), angles.sin().half())
        reqs = [dict(adapter_dir=d, input_id=[1]) for d in ("a", "b")]
        sms = torch.cuda.get_device_properties(pool.device).multi_processor_count
        with patch.object(layer_ops, "reconstruct_paged_bounded", wraps=layer_ops.reconstruct_paged_bounded) as project:
            first = runtime.acquire_many(reqs, infer)
            self.assertEqual(runtime.last_reconstruction_profile, dict(rank=64, k_workers=12*sms, v_workers=12*sms))
            self.assertEqual(project.call_count, 2 * store.layer_num)
            self.assertTrue(all(not call.kwargs["uniform_rank"] for call in project.call_args_list))
            banks = pool.key_buffer + pool.value_buffer
            reference = [bank[first["b"]].clone() for bank in banks]
            cache.release_many(["a", "b"])
            self.assertTrue(cache.evict("b"))

            project.reset_mock()
            rebuilt = runtime.acquire_many(reqs, infer)
            self.assertEqual(runtime.last_reconstruction_profile, dict(rank=32, k_workers=6*sms, v_workers=24*sms))
            self.assertEqual(project.call_count, 2 * store.layer_num)
            self.assertTrue(all(call.kwargs["uniform_rank"] and call.kwargs["tuning_rank"] == 32
                                for call in project.call_args_list))
            for bank, expected in zip(banks, reference):
                torch.testing.assert_close(bank[rebuilt["b"]], expected, atol=1e-4, rtol=2e-3)
            project.reset_mock()
            previous = runtime.transfer_stats()
            runtime.acquire_many(reqs, infer)
            project.assert_not_called()
            self.assertEqual(runtime.transfer_stats(), previous)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for layer-prefetched MiniKV")
    def test_v1cache_jenga_layer_order_and_partial_upload_retry(self):
        from slora.common.lowra_layer_runtime import reconstruct_prefix_layer

        pool, store, infer, cache, runtime, _ = self.fixture("cuda", V1CACHE_JENGA)
        requests = [dict(adapter_dir="b", input_id=[1])]
        before = pool.mem_state.clone()
        upload = store.upload_mini_layers
        steps = []

        def copy_layer(directory, runs, pool, layers):
            layer, = layers
            steps.append(("mini", layer))
            return upload(directory, runs, pool, layers)

        def fail_copy(directory, runs, pool, layers):
            size = copy_layer(directory, runs, pool, layers)
            if layers == (1,):
                raise RuntimeError("interrupted layer upload")
            return size

        def reconstruct(static, adapter, metadata, layer, *args, **kwargs):
            steps.append(("begin", layer))
            reconstruct_prefix_layer(static, adapter, metadata, layer, *args, **kwargs)
            steps.append(("end", layer))

        with patch.object(store, "upload_mini_layers", fail_copy), self.assertRaisesRegex(RuntimeError, "interrupted"):
            runtime.acquire_many(requests, infer)
        self.assertTrue(torch.equal(before, pool.mem_state))
        self.assertFalse(cache.entries)
        self.assertIn("b", infer.pending_weights)
        steps.clear()
        with patch.object(store, "upload_mini_layers", copy_layer), \
                patch("slora.common.streamed_reconstruct.reconstruct_prefix_layer", reconstruct):
            runtime.acquire_many(requests, infer)
        self.assertEqual(steps, [("mini", 0), ("begin", 0), ("mini", 1), ("end", 0),
                                 ("begin", 1), ("mini", 2), ("end", 1), ("begin", 2), ("end", 2)])
        self.assertNotIn("b", infer.pending_weights)
        self.assertEqual(runtime.peak_mini_slots, mini_kv_slots(store.prefix_len, 19, pool.cell_size))
        self.assertEqual(pool.can_use_mem_size, int(before.sum()) - store.prefix_len)

    def test_toppings_all_cpu_and_failed_upload(self):
        self._check_toppings_split("cpu", (3, 0))
        pool, _, infer, cache, runtime, _ = self.fixture("cpu", TOPPINGS)
        before = pool.mem_state.clone()
        with patch.object(runtime, "_upload_inputs", side_effect=RuntimeError("interrupted upload")):
            with self.assertRaisesRegex(RuntimeError, "interrupted upload"):
                runtime.acquire_many([dict(adapter_dir="a", input_id=[1])], infer)
        self.assertTrue(torch.equal(pool.mem_state, before))
        self.assertFalse(cache.entries)
        self.assertIn("a", infer.pending_weights)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required to check the GPU suffix and result DMA")
    def test_toppings_cuda_handoff_with_fragmented_slots(self):
        for layout in TOPPINGS_LAYOUTS:
            for cut in ((0, 0), (1, 8), (3, 0)):
                with self.subTest(layout=layout, cut=cut):
                    self._check_toppings_split("cuda", cut, layout)

    def test_toppings_one_scatter_preserves_unowned_rows_and_padding(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            pool, store, _, _, _, _ = self.fixture(device, TOPPINGS_ONE)
            slots = pool.alloc(store.prefix_len).flip(0)
            for name, rank in store.lora_ranks.items():
                with self.subTest(device=device, rank=rank):
                    for bank in pool.key_buffer + pool.value_buffer:
                        bank.fill_(-17)
                    host = store.host_mini[name]
                    self.assertEqual(store.upload_mini(name, slots, pool), host.numel() * host.element_size())
                    for layer in range(pool.layer_num):
                        for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                            expected = torch.full((pool.tot_size, pool.cell_size), -17, dtype=host.dtype)
                            expected[slots.cpu(), :rank] = host[layer, side]
                            torch.testing.assert_close(bank[layer].view_as(expected).cpu(), expected, rtol=0, atol=0)

    def test_toppings_one_uses_reserved_slots_when_staging_allocation_fails(self):
        pool, store, _, _, _, _ = self.fixture("cpu", TOPPINGS_ONE)
        slots = pool.alloc(store.prefix_len)
        free = pool.can_use_mem_size
        host = store.host_mini["a"]
        with patch("slora.common.toppings.torch.empty_like", side_effect=torch.cuda.OutOfMemoryError()), \
                self.assertLogs("slora.common.toppings", level="WARNING"):
            size = store.upload_mini("a", slots, pool)
        self.assertEqual(size, host.numel() * host.element_size())
        self.assertEqual(free, pool.can_use_mem_size)
        for layer in range(pool.layer_num):
            for side, bank in enumerate((pool.key_buffer, pool.value_buffer)):
                rows = bank[layer].view(-1, pool.cell_size)
                torch.testing.assert_close(rows[slots, :host.size(-1)], host[layer, side], rtol=0, atol=0)

    def _check_toppings_split(self, device, cut, layout=TOPPINGS):
        from slora.common.toppings import _CpuPrefixJob

        pool, store, infer, _, runtime, adapters = self.fixture(device, layout, heads=2)
        angles = torch.randn(store.prefix_len, pool.head_dim // 2, device=device)
        store.bind_key_rope(angles.cos().half(), angles.sin().half())
        reqs = [dict(adapter_dir=d, input_id=[1]) for d in ("a", "b", "a")]
        before = pool.can_use_mem_size
        mini_slots = sum(store.mini_slot_counts.values())
        ready, handed_off = Event(), Event()
        compute, tile = _CpuPrefixJob.compute, _CpuPrefixJob._compute_block
        upload, gpu = runtime._upload_inputs, runtime._gpu_layers

        def compute_block(job, layer, start, end, weights):
            if (layer, start) == cut:
                ready.set()
                self.assertTrue(handed_off.wait(15))
            return tile(job, layer, start, end, weights)

        def produce(job):
            compute(job)
            ready.set()  # All CPU rows completed before the input copy.

        def upload_inputs(*args):
            upload(*args)
            self.assertTrue(ready.wait(15))

        def gpu_suffix(adapter, metadata, mini_ids, layer, start):
            handed_off.set()
            self.assertEqual((layer, start), cut)
            self.assertFalse(infer.pending_weights)
            self.assertEqual(pool.can_use_mem_size, before - 2 * store.prefix_len - mini_slots)
            return gpu(adapter, metadata, mini_ids, layer, start)

        with patch("slora.common.toppings.CPU_BLOCK_ROWS", 8), patch.object(_CpuPrefixJob, "compute", produce), \
                patch.object(_CpuPrefixJob, "_compute_block", compute_block), \
                patch.object(runtime, "_upload_inputs", upload_inputs), patch.object(runtime, "_gpu_layers", gpu_suffix):
            indices = runtime.acquire_many(reqs, infer)
        self.assertEqual(pool.can_use_mem_size, before - 2 * store.prefix_len)
        cpu_rows = 2 * (store.prefix_len * cut[0] + cut[1])
        self.assertEqual(runtime.cpu_layer_tokens, cpu_rows)
        self.assertEqual(runtime.gpu_layer_tokens, 2 * store.prefix_len * store.layer_num - cpu_rows)
        self.assertEqual(runtime.cpu_prefix_h2d_bytes, cpu_rows * 2 * pool.cell_size * 2)
        self.assertEqual(runtime.peak_mini_slots, mini_slots)
        for d, adapter in adapters.items():
            for layer in range(store.layer_num):
                for side, (base, bank) in enumerate(((store.base_k, pool.key_buffer), (store.base_v, pool.value_buffer))):
                    r = adapter.r
                    b = adapter.layers[layer].w_combined_home[1, (side+1)*r:(side+2)*r].reshape(-1, r)
                    delta = (store.host_mini[d][layer, side].float() @ b.float().T * adapter.scaling).view_as(base[layer])
                    if side == 0:
                        x, y = delta.half().float().chunk(2, dim=-1)
                        c, s = angles.cos().half().cpu()[:, None], angles.sin().half().cpu()[:, None]
                        delta = torch.cat((x*c - y*s, x*s + y*c), -1)
                    expected = (base[layer].cpu().float() + delta).half()
                    torch.testing.assert_close(bank[layer][indices[d]].cpu(), expected, atol=5e-5, rtol=2e-3)

    def _check_mixed_ranks(self, layout, fragment_base=False, heads=1, depth=DEFAULT_FULLPREFIX_BUFFER_LAYERS,
                           **runtime_options):
        pool, store, infer, cache, runtime, adapters = self.fixture("cuda", layout, heads=heads,
                                                                   fragment_base=fragment_base, depth=depth,
                                                                   **runtime_options)
        angles = torch.randn(store.prefix_len, pool.head_dim // 2, device="cuda")
        store.bind_key_rope(angles.cos().half(), angles.sin().half())
        requests = [dict(adapter_dir=d, input_id=[1]) for d in adapters]
        indices = runtime.acquire_many(requests, infer)
        for d, r in store.lora_ranks.items():
            for i in range(store.layer_num):
                for side, (bases, buf) in enumerate(((store.base_k, pool.key_buffer), (store.base_v, pool.value_buffer))):
                    projection = side if layout in PACKED_V1CACHE_LAYOUTS else side + 1
                    b = adapters[d].layers[i].w_combined_home[1, projection*r:(projection+1)*r].reshape(-1, r)
                    delta = store.host_mini[d][i, side].cuda().float() @ b.cuda().float().T * 0.5
                    delta = delta.view(store.prefix_len, heads, pool.head_dim)
                    if side == 0:
                        x, y = delta.half().float().chunk(2, dim=-1)
                        cos, sin = store.key_rope_cos.float()[:, None], store.key_rope_sin.float()[:, None]
                        delta = torch.cat((x*cos - y*sin, x*sin + y*cos), dim=-1)
                    base = bases[i] if store.base_slot_ids is None else bases[i][store.base_slot_ids]
                    expected = base.to(delta.device).float() + delta
                    torch.testing.assert_close(buf[i][indices[d]].float(), expected, atol=1e-4, rtol=2e-3)
        cache.release_many(list(adapters))
        cold = runtime.transfer_stats()
        name = layout.replace("-", "_")
        self.assertEqual(runtime.mini_h2d_bytes, 4 * store.layer_num * store.prefix_len * sum(store.lora_ranks.values()))
        infer.offload_adapters([])
        infer.load_adapters(list(adapters.values()))
        runtime.acquire_many(requests, infer)
        self.assertEqual(runtime.mini_h2d_bytes, cold[name + "_mini_h2d_bytes"])
        self.assertEqual(runtime.weight_h2d_bytes, 2 * cold[name + "_weight_h2d_bytes"])
        if layout == FULLPREFIX_V0:
            self.assertEqual(runtime.base_h2d_bytes, 4 * store.layer_num * store.prefix_len * pool.cell_size)
            self.assertEqual(len(store.stages), depth)
        cache.release_many(list(adapters))
        cache.evict_many(adapters)
        runtime.acquire_many(requests, infer)
        self.assertEqual(runtime.mini_h2d_bytes, 2 * cold[name + "_mini_h2d_bytes"])
        self.assertEqual(runtime.weight_h2d_bytes, 2 * cold[name + "_weight_h2d_bytes"])
        if layout == FULLPREFIX_V0:
            self.assertEqual(runtime.base_h2d_bytes, 2 * cold["fullprefix_v0_base_h2d_bytes"])
        if fragment_base:
            ids = store.base_slot_ids
            saved = [bank[ids].clone() for bank in pool.key_buffer + pool.value_buffer]
            pool.reset_all_pool()
            self.assertFalse(pool.mem_state[ids].any())
            self.assertEqual(pool.can_use_mem_size, pool.tot_size - store.prefix_len)
            for bank, expected in zip(pool.key_buffer + pool.value_buffer, saved):
                torch.testing.assert_close(bank[ids], expected, rtol=0, atol=0)
