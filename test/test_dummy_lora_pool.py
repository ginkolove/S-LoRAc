import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from slora.models.peft.dummy_lora_pool import allocate_dummy_lora_pool
from slora.models.peft.lora_adapter import LoraTpPartAdapter
from slora.server.router.model_infer.infer_adapter import InferAdapter


class DummyLoraPoolTests(unittest.TestCase):
    def test_30b_40_gib_bounds_pinned_allocations(self):
        cfg = dict(num_hidden_layers=60, hidden_size=6656, num_attention_heads=52)
        empty = torch.empty
        sizes = []

        def meta(n, *, dtype, device, pin_memory):
            self.assertEqual((dtype, device, pin_memory), (torch.float16, "cpu", True))
            sizes.append(2 * n)
            return empty(n, dtype=dtype, device="meta")

        with patch.object(torch, "empty", side_effect=meta):
            entries = allocate_dummy_lora_pool([64] * 128, cfg, 40 * 2**30)
        self.assertEqual(sizes, [32 * 2**30, 8 * 2**30])
        self.assertEqual(len(entries), 128)
        self.assertEqual(sum(owner for _, owner in entries), 105)
        for i, (layers, owner) in enumerate(entries):
            self.assertEqual(len(layers), 60)
            self.assertTrue(all(tuple(t.shape) == (2, 256, 52, 128) and t.is_contiguous() for t in layers))
            if not owner:
                self.assertIs(layers, entries[i - 105][0])

    def test_reserves_each_rank_before_mapping_overflow(self):
        cfg = dict(num_hidden_layers=2, hidden_size=8, num_attention_heads=2)
        empty = torch.empty
        with patch.object(torch, "empty", side_effect=lambda n, dtype, **kw: empty(n, dtype=dtype)):
            entries = allocate_dummy_lora_pool([2, 2, 2, 1], cfg, 768)
            self.assertEqual([owner for _, owner in entries], [True, False, False, True])
            self.assertIs(entries[2][0], entries[0][0])
            self.assertNotEqual(entries[0][0][0].data_ptr(), entries[3][0][0].data_ptr())
        with patch.object(torch, "empty", side_effect=AssertionError("budget must be checked first")):
            with self.assertRaisesRegex(ValueError, "one adapter of each rank"):
                allocate_dummy_lora_pool([2, 2, 1], cfg, 512)

    def test_shared_host_weights_match_original_packing_and_page_by_logical_id(self):
        cfg = dict(num_hidden_layers=2, hidden_size=8, num_attention_heads=2)
        empty, rand = torch.empty, torch.rand

        def cpu_rand(shape, *, dtype, device):
            return rand(shape).to(dtype)

        for v1 in (False, True):
            def adapter(i, entry=None):
                return LoraTpPartAdapter(0, 1, f"dummy-lora-30b-rank-2-{i}", cfg, swap=True,
                                         dummy=True, v1cache_packed=v1, dummy_host_entry=entry)

            with self.subTest(v1=v1), patch.object(torch, "rand", side_effect=cpu_rand) as draws:
                with patch.object(torch, "empty", side_effect=lambda n, dtype, **kw: empty(n, dtype=dtype)):
                    entries = allocate_dummy_lora_pool([2, 2], cfg, 512)
                torch.manual_seed(42)
                owner = adapter(0, entries[0])
                alias = adapter(1, entries[1])
                self.assertEqual(draws.call_count, 8 * len(owner.layers))
                torch.manual_seed(42)
                with patch.object(torch.Tensor, "pin_memory", lambda t: t):
                    reference = adapter(0)

                for a, b, ref in zip(owner.layers, alias.layers, reference.layers):
                    self.assertEqual(a.w_combined_home.data_ptr(), b.w_combined_home.data_ptr())
                    self.assertTrue(torch.equal(a.w_combined_home, ref.w_combined_home))
                    for side in "AB":
                        for proj in "qkvo":
                            name = f"{proj}_lora_{side}_home"
                            weight = getattr(b, name)
                            self.assertTrue(torch.equal(weight, getattr(ref, name)))
                            self.assertEqual(weight.untyped_storage().data_ptr(), a.w_combined_home.untyped_storage().data_ptr())
                    a.w_combined = a.w_combined_home.clone()
                    self.assertIsNone(b.w_combined)
                mem = SimpleNamespace(alloc=torch.arange)
                index = empty(0, dtype=torch.long)
                pager = InferAdapter([], index, index, index, empty(0, dtype=torch.float16), mem, {}, {}, 0, None)
                placements = pager.reserve_adapter_slots([owner, alias])
                self.assertEqual(pager.idx_map, {owner.lora_dir: 0, alias.lora_dir: 1})
                self.assertEqual([loc.tolist() for loc in placements], [list(range(8)), list(range(8, 16))])
