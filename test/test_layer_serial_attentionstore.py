"""Double-buffered DRAM prefix serving and its admission budget."""

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from slora.common.layer_serial_attentionstore import LayerSerialAttentionStoreRuntime
from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import FULL_REPREFILL, LAYER_SERIAL, LAYER_SERIAL_ATTENTIONSTORE
from slora.common.prefix_source_cache import HostPrefixBank
from slora.server.router.lowra_fifo_req_queue import LowRAFIFOReqQueue
from slora.server.router.online_req_queue import OnlineReqQueue
from test_online_scheduler import request


class LayerSerialAttentionStoreTests(unittest.TestCase):
    def test_admission_deduplicates_and_rounds_both_banks_together(self):
        reqs = [request(i, d, query=3) for i, d in enumerate("aba")]
        ranks = {"a": 2, "b": 2}
        # Three queries and one decode token each, 16 weight slots, ceil(2*2*7/5) workspace.
        for layers, workspace in ((5, 6), (1, 14)):
            queue = OnlineReqQueue(28 + workspace, 9, 3, 7, LAYER_SERIAL_ATTENTIONSTORE, layer_num=layers)
            plan = queue.plan([], reqs, ranks)
            self.assertEqual((plan.required_slots, plan.prefill_tokens, plan.prefix_build_tokens),
                             (28 + workspace, 9, 0))
            self.assertTrue(plan.fits)
            queue.max_total_tokens -= 1
            self.assertFalse(queue.plan([], reqs, ranks).fits)

        def minimum_fifo_budget(mode):
            for budget in range(34, 160):
                q = LowRAFIFOReqQueue(budget, 128, 3, 7, mode, layer_num=5)
                q.waiting_req_list = list(reqs)
                batch = q.generate_new_batch(None, ranks)
                if batch and len(batch.reqs) == 3:
                    return budget
            self.fail("FIFO did not admit the batch")

        self.assertEqual(minimum_fifo_budget(LAYER_SERIAL_ATTENTIONSTORE), minimum_fifo_budget(LAYER_SERIAL) + 3)

    def test_full_prompt_and_distinct_real_host_prefixes(self):
        from benchmarks.lowra_saturation_exp import parse_args, request_payload, server_command
        argv = ["benchmark", "--mode", LAYER_SERIAL_ATTENTIONSTORE, "--output-dir", "/tmp/unused",
                "--prefix-len", "7", "--query-len", "3", "--prompt-token-id", "11", "--cpu-prefix-pool-gb", "1"]
        with patch("sys.argv", argv):
            args = parse_args()
        payload = request_payload(dict(req_id="r", adapter_dir="a"), args)
        self.assertEqual(payload["inputs"], [11] * 10)
        command = server_command(args, Path("/tmp/unused/runtime.jsonl"))
        self.assertEqual(command[command.index("--cpu-prefix-token-id") + 1], "11")
        self.assertEqual(command[command.index("--cpu-prefix-pool-gb") + 1], "1")
        with patch("sys.argv", argv + ["--scheduler", "slora", "--output-len", "1", "--batch-max-tokens", "4"]):
            self.assertEqual(parse_args().batch_max_tokens, 4)
        pool = MemoryAllocator(20, 20, torch.float32, 1, 2, 3, device="cpu")
        with self.assertRaisesRegex(ValueError, "distinct adapter prefixes"):
            HostPrefixBank(pool, [11] * 7, "ab", byte_cap=7 * 3 * 16, mode=LAYER_SERIAL_ATTENTIONSTORE)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LayerSerialAttentionStoreCudaTests(unittest.TestCase):
    def make_runtime(self, layers):
        pool = MemoryAllocator(40, 40, torch.float32, 1, 2, layers, dynamic_layer_workspace=True)
        bank = HostPrefixBank(pool, [10] * 7, "ab", mode=LAYER_SERIAL_ATTENTIONSTORE)
        rows = torch.arange(14, dtype=pool.dtype).view(7, 1, 2)
        for directory, offset in (("a", 100), ("b", 1000)):
            bank.entries[directory] = [(rows + offset + 20*i, -rows - offset - 20*i) for i in range(layers)]
        bank.staging_rows = 3
        runtime = LayerSerialAttentionStoreRuntime(bank)
        self.addCleanup(runtime.executor.shutdown)
        return runtime, pool

    def test_prefetch_and_reuse_after_last_reader_with_fragmentation(self):
        runtime, pool = self.make_runtime(5)
        pool.prefix_workspace_k.fill_(-1)
        pool.prefix_workspace_v.fill_(-1)
        held = pool.alloc(40)
        pool.free(held[::2])
        frame = runtime.prepare("aba")
        self.assertEqual(pool.tot_size - pool.can_use_mem_size, 20 + 6)
        self.assertEqual(frame.prefix_request_ids.tolist(), [0, 1, 0])
        self.assertEqual(frame.tables.unique().numel(), 28)
        self.assertTrue(torch.equal(frame.prefix_index_table(0), frame.prefix_index_table(2)))
        self.assertTrue(torch.equal(frame.prefix_index_table(1), frame.prefix_index_table(3)))
        entered, proceed = threading.Event(), threading.Event()
        upload = runtime.upload_layer

        def pause_lookahead(layer, *args):
            if layer == 1:
                entered.set()
                if not proceed.wait(10):
                    raise TimeoutError("layer 0 waited for layer 1")
            return upload(layer, *args)

        observed = []
        try:
            with patch.object(runtime, "upload_layer", side_effect=pause_lookahead):
                for layer in range(pool.layer_num):
                    frame.before_layer(layer)
                    if layer == 0:
                        self.assertTrue(entered.wait(10))
                    frame.before_attention(layer)
                    if layer == 0:
                        proceed.set()
                    # Leave queued GPU readers outstanding while the CPU submits the overwrite.
                    torch.cuda._sleep(2_000_000)
                    slots = frame.prefix_index_table(layer)
                    observed.append([dest[slots] for dest in frame.buffers(layer)])
                    frame.after_attention(layer)
        finally:
            proceed.set()
            frame.finish()
        for layer, pair in enumerate(observed):
            for side, value in enumerate(pair):
                expected = torch.stack([runtime.bank.entries[d][layer][side] for d in "ab"])
                torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)
        for buf in (*pool.key_buffer, *pool.value_buffer):
            self.assertTrue((buf[held[1::2]] == -1).all())
        self.assertEqual(runtime.h2d_bytes, 2 * runtime.bank.entry_bytes)
        self.assertEqual(pool.can_use_mem_size, 20)

    def test_failed_and_cancelled_frames_release_pages_for_retry(self):
        runtime, pool = self.make_runtime(3)
        frame = runtime.prepare("a")
        frame.finish()  # Cancel before the first attention.
        self.assertEqual(pool.can_use_mem_size, pool.tot_size)
        with patch.object(runtime, "_copy_tensor", side_effect=RuntimeError("copy failed")):
            frame = runtime.prepare("a")
            frame.before_layer(0)
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                frame.before_attention(0)
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                frame.finish()
        self.assertEqual(pool.can_use_mem_size, pool.tot_size)
        frame = runtime.prepare("b")
        for layer in range(pool.layer_num):
            frame.before_layer(layer)
            frame.before_attention(layer)
            for side, buf in enumerate(frame.buffers(layer)):
                torch.testing.assert_close(buf[frame.prefix_index_table(layer)[0]].cpu(),
                                           runtime.bank.entries["b"][layer][side], rtol=0, atol=0)
            frame.after_attention(layer)
        frame.finish()
        self.assertEqual(runtime.prefix_loads, 1)
        self.assertEqual(pool.can_use_mem_size, pool.tot_size)

    def test_logits_through_prefill_decode_filter_merge_and_reset(self):
        from benchmarks.lowra_layer_profile import build_server
        from slora.server.router.model_infer.post_process import sample

        reference = []
        for mode in (FULL_REPREFILL, LAYER_SERIAL_ATTENTIONSTORE):
            args = SimpleNamespace(seed=42, dummy=True, smoke=True, model_dir="huggyllama/llama-7b",
                adapter_base="dummy-lora-7b-rank-16", mode=mode, prefix_len=257, query_len=8, output_len=7,
                batch_size=3, unique_loras=2, num_adapters=2, rank=16, nonzero_prefix=False)
            server, _, reqs, _ = build_server(args)
            runtime = server.lowra_runtime
            if mode == LAYER_SERIAL_ATTENTIONSTORE:
                self.addCleanup(runtime.executor.shutdown)
                self.assertIsNone(server.lowra_prefix_cache)
                invalid = dict(reqs[0], prefix_input_ids=[11] * 257)
                with self.assertRaisesRegex(ValueError, "does not match the CPU bank"):
                    server.exposed_add_batch("wrong", [invalid], "fp16")
            logits = []

            def capture(values, batch):
                logits.append(values.detach().cpu())
                return sample(values, batch)

            with patch("slora.server.router.model_infer.model_rpc.sample", side_effect=capture):
                server.exposed_add_batch("old", reqs, "fp16")
                server.exposed_prefill_batch("old")
                server.exposed_decode_batch("old")
                server.exposed_filter_batch("old", ["0", "2"])
                server.exposed_decode_batch("old")
                server.exposed_add_batch("new", [dict(reqs[1], request_id="new", input_id=[12] * 3)], "fp16")
                server.exposed_prefill_batch("new")
                server.exposed_merge_batch("old", "new")
                server.exposed_decode_batch("old")
                server.exposed_remove_batch("old")
            if mode == FULL_REPREFILL:
                reference = logits
            else:
                self.assertEqual(len(logits), len(reference))
                for actual, expected in zip(logits, reference):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                pool = server.model.mem_manager
                self.assertEqual(pool.peak_workspace_tokens, 2 * 2 * 257)
                self.assertEqual(runtime.h2d_bytes, 8 * runtime.bank.entry_bytes)
                reset = server.exposed_reset_lowra_runtime()
                self.assertEqual(reset["free_slots_after"], reset["total_slots"])
                self.assertEqual(reset["layer_serial_attentionstore_prefix_loads"], 8)
                self.assertEqual(runtime.h2d_bytes, 0)
                self.assertEqual(len(runtime.bank.entries), 2)
