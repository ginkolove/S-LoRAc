"""Layout accounting, asynchronous weight readiness, and full-path numerical regression."""

from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from slora.common.full_reconstruct import FullReconstructPrefixKVCache
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import (
    CPU_BASELINE, CPU_ZERO, PACKED_V1CACHE_LAYOUTS, PINGPONG_LAYOUTS, POOLED_MINI_LAYOUTS,
    DYNAMIC_BASE_LAYOUTS, TOPPINGS_LAYOUTS, TOPPINGS, TOPPINGS_JENGA, TOPPINGS_ONE,
    FULLPREFIX_V0, V1CACHE_JENGA, V1CACHE_JENGA1, V1CACHE_JENGA2, mini_kv_slots,
)
from slora.common.streamed_reconstruct import (
    StreamedFullReconstructRuntime, StreamedPrefixStore, _WeightQueue, _pending_uploads, _prefill_blocks,
    streamed_layout_budget,
)
from slora.server.router.model_infer.infer_adapter import StreamedInferAdapter


class LayoutBudgetTests(unittest.TestCase):
    def test_layout_is_explicit_and_only_applies_to_full_reconstruction(self):
        from benchmarks.lowra_saturation_exp import parse_args, server_command

        argv = ["bench", "--mode", "minikv-full_reconstruct", "--output-dir", "/tmp/unused"]
        with patch("sys.argv", argv):
            resident = parse_args()
        with patch.dict("os.environ", {"SLORA_STREAMED_KV_B_FIRST": "0"}), \
                patch("sys.argv", argv + ["--full-reconstruct-layout", "streamed"]):
            streamed = parse_args()
        self.assertEqual(resident.full_reconstruct_layout, "resident")
        self.assertNotIn("--full-reconstruct-layout", server_command(resident, Path("/tmp/stats")))
        command = server_command(streamed, Path("/tmp/stats"))
        self.assertEqual(command[command.index("--full-reconstruct-layout") + 1], "streamed")
        self.assertNotIn("--streamed-kv-b-first", command)
        with patch("sys.argv", argv + ["--full-reconstruct-layout", "streamed", "--streamed-kv-b-first"]):
            self.assertIn("--streamed-kv-b-first", server_command(parse_args(), Path("/tmp/stats")))
        with patch.dict("os.environ", {"SLORA_STREAMED_KV_B_FIRST": "1"}), \
                patch("sys.argv", argv + ["--full-reconstruct-layout", "streamed"]):
            self.assertIn("--streamed-kv-b-first", server_command(parse_args(), Path("/tmp/stats")))
        with patch("sys.argv", argv + ["--streamed-kv-b-first"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args()
        for layout in ("v1cache-contiguous", "v1cache", V1CACHE_JENGA, *DYNAMIC_BASE_LAYOUTS, *PINGPONG_LAYOUTS):
            with patch("sys.argv", argv + ["--full-reconstruct-layout", layout]):
                args = parse_args()
            self.assertTrue(args.streamed_kv_b_first)
            command = server_command(args, Path("/tmp/stats"))
            self.assertEqual(command[command.index("--full-reconstruct-layout") + 1], layout)
            self.assertIn("--streamed-kv-b-first", command)
        argv[2] = "minikv-layer_serial"
        with patch("sys.argv", argv + ["--full-reconstruct-layout", "streamed"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_gpu_charge_includes_layer_zero_and_only_the_feasible_miss_buffers(self):
        ranks = dict(a=8, b=16, c=32, d=64)
        for layers in (1, 2, 5):
            config = dict(num_hidden_layers=layers, hidden_size=128)
            cap, slots = streamed_layout_budget(37, ranks.values(), config, 3 * 37)
            self.assertEqual(cap, 0 if layers == 1 else 96)
            store = StreamedPrefixStore(37, list(ranks), ranks, layers, 1, 1, 128,
                                        staging_rank=cap, device="cpu")
            self.assertEqual(len(store.mini_k), 1)
            self.assertEqual(len(store.stages), min(2, layers - 1))
            buffers = store.base_k + store.base_v + store.mini_k + store.mini_v + store.stages
            elements = sum(t.numel() for t in buffers)
            slot_size = 2 * layers * 128
            self.assertEqual(slots, (elements + slot_size - 1) // slot_size)
            self.assertEqual(sum(t.numel() for t in store.host_mini.values()),
                             2 * (layers - 1) * 37 * sum(ranks.values()))

    def test_pingpong_banks_have_fixed_adapter_offsets_and_include_layer_zero(self):
        config = dict(num_hidden_layers=40, hidden_size=5120)
        self.assertEqual(streamed_layout_budget(10000, [16] * 128, config, 65000, pingpong=True),
                         (2048, 10200))
        ranks = dict(a=2, b=4, c=8)
        store = StreamedPrefixStore(7, list(ranks), ranks, 4, 1, 1, 16, device="cpu",
                                    staging_rank=sum(ranks.values()), pingpong=True)
        self.assertEqual(len(store.stages), 2)
        self.assertEqual(store.mini_k + store.mini_v, [])
        for bank in store.stages:
            self.assertEqual(bank.numel(), 2 * 7 * sum(ranks.values()))
        for host in store.host_mini.values():
            host.normal_()
        store.restore_layer_zero(list(ranks))
        original = store.stages[0].clone()
        start = store.get_lora_rank_range_by_dir("b")[0]
        store.stage_layer(2, store.stages[0], ["b"], [start])
        expected = original.clone()
        expected.view(-1)[2*7*start:2*7*(start + ranks["b"])] = store.host_mini["b"][2].reshape(-1)
        torch.testing.assert_close(store.stages[0], expected)
        store.restore_layer_zero(["b"])
        torch.testing.assert_close(store.stages[0], original)

    def test_pingpong_copy_order_and_last_bank_fence(self):
        for layers in (1, 2, 4, 5):
            store = StreamedPrefixStore(3, ["a"], {"a": 1}, layers, 1, 1, 16,
                                        device="cpu", staging_rank=1, pingpong=True)
            pool = SimpleNamespace(key_buffer=[None] * layers, value_buffer=[None] * layers)
            steps = []

            def reconstruct(static, infer, metadata, layer, k, v, *, staged_mini, prefetch_next):
                self.assertIs(staged_mini, store.stages[layer % 2])
                steps.append(("K", layer))
                prefetch_next(layer + 1)
                steps.append(("rope", layer))

            def remaining(pool, layer, uploads, misses):
                steps.append(("other", layer))
                return ()

            def stage(layer, bank, directories, offsets):
                self.assertIs(bank, store.stages[layer % 2])
                steps.append(("mini", layer))
                return 12

            def restore(directories):
                steps.append(("restore", 0))
                return 12

            with patch("torch.cuda.Stream"), patch("torch.cuda.current_stream"), patch("torch.cuda.Event"), \
                    patch("torch.cuda.stream", return_value=nullcontext()), \
                    patch("slora.common.streamed_reconstruct.reconstruct_prefix_layer", reconstruct), \
                    patch("slora.common.streamed_reconstruct._prefill_layer_blocks", remaining), \
                    patch.object(store, "stage_layer", stage), \
                    patch.object(store, "restore_layer_zero", restore):
                runtime = StreamedFullReconstructRuntime(store, pool, FullReconstructPrefixKVCache(3, pool))
                with patch.object(runtime, "_copy_required_b", side_effect=lambda _, i: steps.append(("B", i))):
                    runtime._build_pingpong(["a"], None, None, {})
            expected = [("B", 0)]
            for layer in range(layers - 1):
                expected += [("K", layer), ("B", layer + 1), ("mini", layer + 1),
                             ("rope", layer), ("other", layer + 1)]
            expected += [("K", layers - 1), ("other", 0)]
            if layers > 2 and layers % 2 == 0:
                expected.append(("restore", 0))
            expected.append(("rope", layers - 1))
            if layers > 2 and layers % 2:
                expected.append(("restore", 0))
            self.assertEqual(steps, expected)

    def test_v1cache_contiguous_fallback_rollback_and_budgeted_transfers(self):
        pool = MemoryAllocator(40, 40, torch.float32, 1, 4, 1, device="cpu")
        reserved = pool.alloc(32)
        pool.free(reserved[::2])  # Leaves eight contiguous slots and sixteen isolated holes.
        empty = torch.empty(0, dtype=torch.long)
        infer = StreamedInferAdapter([], empty, empty, empty, torch.empty(0), pool, {}, {}, 0, None,
                                     layout="v1cache")
        rank = 2
        canonical = torch.arange(64, dtype=torch.float32).view(2, 4, rank, 1, 4)
        packed = canonical[:, [1, 2, 0, 3]].reshape(2, 4 * rank, 1, 4)
        adapters = [SimpleNamespace(lora_dir=d, r=rank, scaling=1.0,
                                    layers=[SimpleNamespace(w_combined_home=packed)]) for d in ("a", "b")]
        infer.load_adapters([*adapters, adapters[0]])
        self.assertEqual((infer.contiguous_allocations, infer.fragmented_allocations), (1, 1))
        free_before = pool.mem_state.clone()
        with self.assertRaisesRegex(Exception, "no enough pool space"):
            infer.load_adapters([SimpleNamespace(lora_dir="c", r=1), SimpleNamespace(lora_dir="d", r=4)])
        self.assertTrue(torch.equal(pool.mem_state, free_before))
        self.assertEqual(pool.can_use_mem_size, 8)
        self.assertEqual(infer.adapter_dirs, ["a", "b"])
        self.assertEqual((infer.contiguous_allocations, infer.fragmented_allocations), (1, 1))

        uploads = _pending_uploads(["a", "b"], infer)
        self.assertEqual([len(u.runs) for u in uploads.values()], [1, 8])
        direct = list(_prefill_blocks(pool, 1, {"a": uploads["a"]}, {"a"}))
        self.assertEqual([len(src) for _, src in direct], [4 * rank, 2 * rank])
        runtime = SimpleNamespace(mem_manager=pool, weight_h2d_bytes=0)
        StreamedFullReconstructRuntime._copy_required_b(runtime, list(uploads.values()), 0)
        queue = _WeightQueue(_prefill_blocks(pool, 1, uploads, set(uploads)))
        self.assertEqual(queue.copy(17), 16)  # One row, with a partial block carried to the next round.
        self.assertEqual(queue.copy(), 2 * 6 * rank * 16 - 16)
        for pages in infer.a_loc.split(4 * rank):
            for side, buf in enumerate((pool.key_buffer, pool.value_buffer)):
                torch.testing.assert_close(buf[0][pages], canonical[side].reshape(4 * rank, 1, 4))

    def test_b_first_queue_order_and_staging_fences(self):
        compute, copy = Mock(), Mock()
        steps, ready_waits, window_waits, budgets = [], [], [], []
        last_compute = None

        class Event:
            def __init__(self, **kwargs):
                self.recorded = None

            def record(self, stream):
                self.recorded = (stream, last_compute if stream is compute else steps[-1])

            def query(self):
                return False

        def wait_for_inputs(event):
            nonlocal last_compute
            ready_waits.append(event.recorded)
            last_compute = ("ready", len(ready_waits) - 1)

        compute.wait_event.side_effect = wait_for_inputs
        copy.wait_event.side_effect = lambda event: window_waits.append(event.recorded)
        for layers in (1, 2, 5):
            steps.clear()
            ready_waits.clear()
            window_waits.clear()
            budgets.clear()
            store = StreamedPrefixStore(3, ["a"], {"a": 1}, layers, 1, 1, 16,
                                        staging_rank=1, device="cpu")
            pool = SimpleNamespace(key_buffer=[torch.zeros(8, 1, 16) for _ in range(layers)],
                                   value_buffer=[torch.zeros(8, 1, 16) for _ in range(layers)])
            infer = SimpleNamespace(mem_manager=pool, idx_map={"a": 0}, a_loc=torch.arange(4),
                                    a_start=torch.tensor([0]), a_len=torch.tensor([4]), a_scaling=torch.ones(1))
            outputs = {t.data_ptr(): (side, i) for side, bufs in (("K", pool.key_buffer), ("V", pool.value_buffer))
                       for i, t in enumerate(bufs)}

            def kernel(base, mini, weights, out, *args, **kwargs):
                nonlocal last_compute
                last_compute = outputs[out.data_ptr()]
                steps.append(last_compute)

            def required(uploads, layer):
                steps.append(("B", layer))
                return 64

            def query_weights(budget=None):
                budgets.append(budget)
                steps.append(("query", "tail" if budget is None else "budget"))
                return 0

            with patch("torch.cuda.Stream", return_value=copy), patch("torch.cuda.current_stream", return_value=compute), \
                    patch("torch.cuda.Event", Event), patch("torch.cuda.stream", return_value=nullcontext()), \
                    patch("slora.common.streamed_reconstruct._WeightQueue") as queue, \
                    patch("slora.common.lowra_layer_runtime.lowra_reconstruct_batched", side_effect=kernel):
                cache = FullReconstructPrefixKVCache(store.prefix_len, pool)
                runtime = StreamedFullReconstructRuntime(store, pool, cache, kv_b_first=True)
                if layers == 5:
                    runtime.window_bytes_per_prefix = 1024
                queue.return_value.copy.side_effect = query_weights
                with patch.object(runtime, "_copy_required_b", side_effect=required), \
                        patch.object(store, "stage_layer", side_effect=lambda i, *args: steps.append(("mini", i))):
                    runtime._build(["a"], {"a": torch.tensor([4, 5, 6])}, infer, {"a": SimpleNamespace(rank=1)})
            expected = [("B", 0)]
            for layer in range(layers):
                expected.append(("K", layer))
                if layer + 1 < layers:
                    expected.extend([("B", layer + 1), ("mini", layer + 1)])
                expected.extend([("V", layer), ("query", "tail" if layer + 1 == layers else "budget")])
            self.assertEqual(steps, expected)
            self.assertEqual(ready_waits, [(copy, ("B", 0))] + [(copy, ("mini", i)) for i in range(1, layers)])
            self.assertEqual(window_waits, [(compute, ("ready", i)) for i in range(layers - 1)])
            # 12 MiniKV bytes plus the mock's 64 K/V-B bytes have priority.
            budget = 1024 - 76 if layers == 5 else 0
            self.assertEqual(budgets, [budget] * (layers - 1) + [None])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for pinned DMA and reconstruction")
class StreamedReconstructionTests(unittest.TestCase):
    def test_compact_dummy_adapter_uses_one_host_storage(self):
        from slora.models.peft.lora_adapter import LoraTpPartAdapter

        config = dict(hidden_size=5120, num_attention_heads=40, num_hidden_layers=2)
        for kvqo in (False, True):
            def adapter(compact):
                torch.manual_seed(42)
                return LoraTpPartAdapter(0, 1, "dummy-lora-13b-rank-128-0", config, swap=True,
                                         dummy=True, v1cache_packed=kvqo, compact_dummy_host=compact)

            original, compact = adapter(False), adapter(True)
            storage = compact.layers[0].w_combined_home.untyped_storage()
            self.assertEqual(storage.nbytes(), 2 * 8 * 128 * 5120 * 2)
            for ref, layer in zip(original.layers, compact.layers):
                self.assertTrue(layer.w_combined_home.is_pinned())
                self.assertEqual(layer.w_combined_home.untyped_storage().data_ptr(), storage.data_ptr())
                self.assertTrue(torch.equal(layer.w_combined_home, ref.w_combined_home))
                for proj in "qkvo":
                    for side in "AB":
                        name = f"{proj}_lora_{side}_home"
                        value = getattr(layer, name)
                        self.assertEqual(value.untyped_storage().data_ptr(), storage.data_ptr())
                        self.assertTrue(torch.equal(value, getattr(ref, name)))

    def test_mixed_rank_cold_hits_misses_scattered_slots_and_retry(self):
        for layout, kv_b_first in (("streamed", False), ("streamed", True),
                                   ("v1cache-contiguous", True), ("v1cache", True)):
            with self.subTest(layout=layout, kv_b_first=kv_b_first):
                self._check_mixed_rank_reconstruction(layout, kv_b_first)

    def test_pingpong_even_and_odd_final_readers_and_partial_retry(self):
        for layout in PINGPONG_LAYOUTS:
            for layers in (4, 5):
                with self.subTest(layout=layout, layers=layers):
                    self._check_mixed_rank_reconstruction(layout, True, layers)

    def _check_mixed_rank_reconstruction(self, layout, kv_b_first, layers=5):
        torch.manual_seed(502)
        prefix, width = 37, 128
        ranks = dict(a=8, b=16, c=32)
        pingpong = layout in PINGPONG_LAYOUTS
        store = StreamedPrefixStore(prefix, list(ranks), ranks, layers, 1, 1, width,
                                    staging_rank=sum(ranks.values()), pingpong=pingpong)
        for tensor in store.base_k + store.base_v + store.mini_k + store.mini_v:
            tensor.normal_(std=0.03)
        torch.cuda.synchronize()  # Finish initial DMA before rewriting the pinned fixture.
        for tensor in store.host_mini.values():
            self.assertTrue(tensor.is_pinned())
            tensor.normal_(std=0.03)
        if pingpong:
            store.restore_layer_zero(list(ranks))
        adapters, canonical = {}, {}
        for directory, rank in ranks.items():
            weights = [torch.randn((2, 4 * rank, 1, width)).mul_(0.03).half().pin_memory() for _ in range(layers)]
            canonical[directory] = weights
            if layout in PACKED_V1CACHE_LAYOUTS:
                weights = [w.view(2, 4, rank, 1, width)[:, [1, 2, 0, 3]].reshape_as(w).pin_memory()
                           for w in weights]
            adapters[directory] = SimpleNamespace(lora_dir=directory, r=rank, scaling=0.5,
                layers=[SimpleNamespace(w_combined_home=w) for w in weights])
        pool = MemoryAllocator(768, 768, torch.float16, 1, width, layers, device="cuda")
        scattered = pool.alloc(300)
        pool.free(scattered[::2])
        cache = FullReconstructPrefixKVCache(prefix, pool)
        runtime = StreamedFullReconstructRuntime(store, pool, cache, kv_b_first=kv_b_first)
        infer = StreamedInferAdapter.init(pool, None, layout=layout)

        def run(directories, mini_rank, weight_rank):
            infer.load_adapters([adapters[d] for d in directories])
            mini_before, weight_before = runtime.mini_h2d_bytes, runtime.weight_h2d_bytes
            runtime.acquire_many([dict(adapter_dir=d) for d in directories], infer)
            self.assertEqual(runtime.mini_h2d_bytes - mini_before, 4 * prefix * (layers - 1 + pingpong) * mini_rank)
            self.assertEqual(runtime.weight_h2d_bytes - weight_before, 16 * width * layers * weight_rank)
            for directory in set(directories):
                self.assertNotIn(directory, infer.pending_weights)
                rank, idx = ranks[directory], infer.idx_map[directory]
                start = int(infer.a_start[idx])
                pages = infer.a_loc[start:start + 4 * rank]
                locs = cache.entries[directory].prefix_indices
                for layer in range(layers):
                    packed = canonical[directory][layer].cuda()
                    torch.testing.assert_close(pool.key_buffer[layer][pages], packed[0], rtol=0, atol=0)
                    torch.testing.assert_close(pool.value_buffer[layer][pages], packed[1], rtol=0, atol=0)
                    for side, (base, out) in enumerate(((store.base_k, pool.key_buffer),
                                                        (store.base_v, pool.value_buffer))):
                        begin, end = store.get_lora_rank_range_by_dir(directory)
                        mini = ((store.mini_k, store.mini_v)[side][0][:, begin:end] if layer == 0 and not pingpong else
                                store.host_mini[directory][layer - store.first_host_layer, side].cuda())
                        b = packed[1, (side + 1) * rank:(side + 2) * rank].reshape(width, rank)
                        expected = base[layer].view(prefix, width).float() + (mini.float() @ b.float().T) * 0.5
                        torch.testing.assert_close(out[layer][locs].view_as(expected).float(), expected,
                                                   rtol=2e-3, atol=2e-4)
            cache.release_many(directories)

        run(["c", "a", "a"], 40, 40)
        infer.offload_adapters([])
        run(["b", "a"], 16, 24)  # Cold adapter weights on both a prefix miss and a prefix hit.
        infer.offload_adapters(["a"])
        run(["a"], 0, 0)
        infer.offload_adapters([])
        run(["a"], 0, 8)
        run(["a"], 0, 0)
        cache.evict("a")
        run(["a"], 8, 0)  # Resident weights, cold prefix.
        cache.evict("c")
        infer.load_adapters([adapters["c"]])
        old_free = pool.can_use_mem_size
        original_stage = store.stage_layer

        def fail_mid_build(layer, *args):
            copied = original_stage(layer, *args)
            if layer == 2:
                raise RuntimeError("interrupted copy")
            return copied

        with patch.object(store, "stage_layer", side_effect=fail_mid_build):
            with self.assertRaisesRegex(RuntimeError, "interrupted copy"):
                runtime.acquire_many([dict(adapter_dir="c"), dict(adapter_dir="a")], infer)
        self.assertEqual(old_free, pool.can_use_mem_size)
        self.assertEqual(cache.entries["a"].ref_count, 0)
        self.assertNotIn("c", cache.entries)
        run(["c"], 32, 32)
        cache.evict_many(list(cache.entries))
        infer.offload_adapters([])
        pool.free(scattered[1::2])
        self.assertEqual(pool.can_use_mem_size, pool.tot_size)

    def test_nonzero_prefill_decode_logits_match_default_and_reset_frees_pages(self):
        self._check_logits(16, 5, (("resident", False), ("streamed", False), ("streamed", True),
                                   ("v1cache-contiguous", True), ("v1cache", True),
                                   ("resident-pingpong", True), ("v1cache-pingpong", True)))

    def test_rank64_long_batched_prefill_logits_match_resident(self):
        self._check_logits(64, 201, (("resident", False), ("v1cache", True), (CPU_BASELINE, False),
                                     (CPU_ZERO, False), (TOPPINGS, False), (TOPPINGS_ONE, False),
                                     (V1CACHE_JENGA, True), (V1CACHE_JENGA1, True), (V1CACHE_JENGA2, True),
                                     (TOPPINGS_JENGA, False), (FULLPREFIX_V0, True)))

    def test_rank128_long_batched_prefill_logits_match_resident(self):
        self._check_logits(128, 201, (("resident", False), (CPU_BASELINE, False),
                                      (V1CACHE_JENGA, True), (V1CACHE_JENGA1, True), (V1CACHE_JENGA2, True),
                                      (TOPPINGS_JENGA, False)))

    def _check_logits(self, rank, query_len, layouts):
        from benchmarks.lowra_layer_profile import build_server
        from slora.server.router.model_infer.post_process import sample

        outputs = []
        for layout, kv_b_first in layouts:
            args = SimpleNamespace(mode="minikv-full_reconstruct", full_reconstruct_layout=layout,
                    streamed_kv_b_first=kv_b_first,
                    seed=42, dummy=True, smoke=True, model_dir="huggyllama/llama-7b",
                    adapter_base=f"dummy-lora-7b-rank-{rank}", rank=rank, prefix_len=129, query_len=query_len,
                    output_len=4, batch_size=3, unique_loras=2, num_adapters=3, nonzero_prefix=True)
            server, _, requests, _ = build_server(args)
            steps = []
            def capture(logits, batch):
                steps.append(logits.detach().clone())
                return sample(logits, batch)
            with patch("slora.server.router.model_infer.model_rpc.sample", side_effect=capture):
                server.exposed_add_batch("test", requests, "fp16")
                server.exposed_prefill_batch("test")
                for _ in range(3):
                    server.exposed_decode_batch("test")
                server.exposed_remove_batch("test")
            if layout in DYNAMIC_BASE_LAYOUTS:
                live = server.exposed_lowra_runtime_stats()
                self.assertEqual(live["persistent_total_slots"], server.model.mem_manager.tot_size)
                self.assertEqual(live["private_kv_slots"], 0)
                self.assertEqual(live["persistent_used_slots"],
                                 live["prefix_slots"] + live["adapter_slots"] + args.prefix_len)
            stats = server.exposed_reset_lowra_runtime()
            self.assertEqual(stats["free_slots_after"] + stats.get("base_prefix_slots", 0), stats["total_slots"])
            if layout in POOLED_MINI_LAYOUTS:
                self.assertEqual(stats["base_prefix_slots"], 0 if layout == FULLPREFIX_V0 else args.prefix_len)
                self.assertGreater(stats[layout.replace("-", "_") + "_weight_h2d_bytes"], 0)
                count = mini_kv_slots(args.prefix_len, rank, server.model.mem_manager.cell_size, layout)
                self.assertEqual(stats[layout.replace("-", "_") + "_peak_mini_slots"], args.unique_loras * count)
                if layout in TOPPINGS_LAYOUTS:
                    name = layout.replace("-", "_")
                    self.assertEqual(stats[name + "_cpu_layer_tokens"] + stats[name + "_gpu_layer_tokens"],
                                     args.unique_loras * args.prefix_len * server.model.mem_manager.layer_num)
                    self.assertGreater(stats[name + "_input_window_ms"], 0)
                    self.assertEqual(server.lowra_runtime.cpu_layer_tokens + server.lowra_runtime.gpu_layer_tokens, 0)
                self.assertEqual(server.lowra_runtime.weight_h2d_bytes, 0)
            elif layout != "resident":
                self.assertGreater(stats["streamed_weight_h2d_bytes"], 0)
                self.assertEqual(server.lowra_runtime.weight_h2d_bytes, 0)
            if layout.startswith("v1cache"):
                self.assertEqual(stats["v1cache_contiguous_allocations"], 2)
                self.assertEqual(stats["v1cache_fragmented_allocations"], 0)
            outputs.append(steps)
        self.assertEqual(len(outputs[0]), 4)
        for streamed in outputs[1:]:
            for actual, resident in zip(streamed, outputs[0]):
                torch.testing.assert_close(actual, resident, rtol=0, atol=0)
