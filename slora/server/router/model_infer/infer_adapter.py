from dataclasses import dataclass, field
import numpy as np
import torch
from typing import List, Dict, Any
import time

from slora.common.mem_allocator import MemoryAllocator
from slora.common.prefix_modes import (
    LAYER_SERIAL_BINGXING, PACKED_V1CACHE_LAYOUTS, TOPPINGS_LAYOUTS, V1CACHE_LAYOUTS, mini_kv_slots,
)
from slora.utils.infer_utils import calculate_time, mark_start, mark_end


@dataclass
class InferAdapter:
    adapter_dirs: List[str]  # all adapters on the server
    a_loc: torch.Tensor  # a_loc[i] is a list of indices occupied by adapter i
    a_start: torch.Tensor  # a_start[i] is the start location of adapter i
    a_len: torch.Tensor  # a_len[i] is the number of cells occupied by adapter i
    a_scaling: torch.Tensor  # a_scaling[i] is the scaling factor of adapter i
    mem_manager: MemoryAllocator

    idx_map: Dict[str, int]
    prefetch_tag: Dict[str, int]
    cur_tag: int

    prefetch_stream: Any

    @classmethod
    def init(cls, mem_manager, prefetch_stream, **options):
        return cls(
            adapter_dirs=[],
            a_loc=torch.empty(0, dtype=torch.long, device="cuda"),
            a_start=torch.empty(0, dtype=torch.long, device="cuda"),
            a_len=torch.empty(0, dtype=torch.long, device="cuda"),
            a_scaling=torch.empty(0, dtype=torch.float16, device="cuda"),
            mem_manager=mem_manager,
            idx_map={},
            prefetch_tag={},
            cur_tag=0,
            prefetch_stream=prefetch_stream,
            **options,
        )


    # @calculate_time(show=True, min_cost_ms=0)
    def load_lora_A(self, adapter, loc, prefetch=False):
        r = adapter.r
        h = adapter.network_config["hidden_size"]
        head_num = adapter.network_config["num_attention_heads"]
        head_dim = h // head_num

        for i in range(adapter.network_config["num_hidden_layers"]):
            adapter.layers[i].load_to_gpu(prefetch=prefetch)
            #self.mem_manager.key_buffer[i][loc[:r]] = adapter.layers[i].q_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r:r * 2]] = adapter.layers[i].k_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 2:r * 3]] = adapter.layers[i].v_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 3:r * 4]] = adapter.layers[i].o_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)

            w_combined = adapter.layers[i].w_combined
            self.mem_manager.key_buffer[i][loc] = w_combined[0]

            #self.mem_manager.key_buffer[i][loc[:r]] = w_combined[0].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r:r * 2]] = w_combined[1].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 2:r * 3]] = w_combined[2].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 3:r * 4]] = w_combined[3].T.reshape(r, head_num, head_dim)

            adapter.layers[i].offload_from_gpu()


    # @calculate_time(show=True, min_cost_ms=0)
    def load_lora_B(self, adapter, loc, prefetch=False):
        r = adapter.r
        h = adapter.network_config["hidden_size"]
        head_num = adapter.network_config["num_attention_heads"]
        head_dim = h // head_num
        for i in range(adapter.network_config["num_hidden_layers"]):
            adapter.layers[i].load_to_gpu(prefetch=prefetch)
            # this copy on gpu takes very few time, ~3ms for the following lines of copy
            #self.mem_manager.value_buffer[i][loc[:r]] = adapter.layers[i].q_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r:r * 2]] = adapter.layers[i].k_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 2:r * 3]] = adapter.layers[i].v_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 3:r * 4]] = adapter.layers[i].o_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)

            w_combined = adapter.layers[i].w_combined
            self.mem_manager.value_buffer[i][loc] = w_combined[1]

            #self.mem_manager.value_buffer[i][loc[:r]] = w_combined[4].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r:r * 2]] = w_combined[5].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 2:r * 3]] = w_combined[6].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 3:r * 4]] = w_combined[7].reshape(r, head_num, head_dim)

            adapter.layers[i].offload_from_gpu()

    # @calculate_time(show=True, min_cost_ms=0)
    def load_adapters(self, adapters, prefetch=False):
        # func_name = "realload" if not prefetch else "prefetch"
        # mark_start(func_name)
        if len(adapters) == 0:
            print(f"load 0 adapters, {len(self.adapter_dirs)} in total")
            return

        if prefetch:
            self.cur_tag ^= 1
            capacity = self.mem_manager.can_use_mem_size
            new_adapters = []
            tot_size = 0
            # mark_start("load scan")
            for adapter in adapters:
                self.prefetch_tag[adapter.lora_dir] = self.cur_tag
                if adapter is not None and adapter.lora_dir not in self.idx_map:
                    if tot_size + adapter.r * 4 > capacity:
                        break
                    new_adapters.append(adapter)
                    tot_size += adapter.r * 4
            # mark_end("load scan")
            print(f"prefetch {len(new_adapters)} adapters, "
                  f"{len(self.adapter_dirs) + len(new_adapters)} in total")
        else:
            new_adapters = [adapter for adapter in adapters
                            if adapter is not None and adapter.lora_dir not in self.idx_map]
            print(f"load {len(new_adapters)} adapters, {len(self.adapter_dirs) + len(new_adapters)} in total")

        locations = self.reserve_adapter_slots(new_adapters)
        stream = self.prefetch_stream if prefetch else None
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for adapter, loc in zip(new_adapters, locations):
                if stream is not None:
                    loc.record_stream(stream)
                self.load_lora_A(adapter, loc, prefetch)
                self.load_lora_B(adapter, loc, prefetch)

    def reserve_adapter_slots(self, new_adapters):
        """Install the paging map before either eager or layer-streamed weight copies."""
        if not new_adapters:
            return []
        lengths = [4 * adapter.r for adapter in new_adapters]
        new_loc = self.mem_manager.alloc(sum(lengths))
        if new_loc is None:
            raise RuntimeError("not enough paging slots for adapter weights")
        try:
            locations = new_loc.split(lengths)
            self._install_adapter_slots(new_adapters, lengths, [new_loc])
        except Exception:
            self.mem_manager.free(new_loc)
            raise
        return locations

    def _install_adapter_slots(self, new_adapters, lengths, logical_locations):
        starts = []
        offset = self.a_loc.numel()
        for length in lengths:
            starts.append(offset)
            offset += length
        a_start = torch.cat((self.a_start, self.a_start.new_tensor(starts)))
        a_len = torch.cat((self.a_len, self.a_len.new_tensor(lengths)))
        a_loc = torch.cat([self.a_loc, *logical_locations])
        a_scaling = torch.cat((self.a_scaling, self.a_scaling.new_tensor(
            [adapter.scaling for adapter in new_adapters])))
        directories = self.adapter_dirs + [a.lora_dir for a in new_adapters]
        idx_map = {directory: index for index, directory in enumerate(directories)}
        self.a_start, self.a_len, self.a_loc, self.a_scaling = a_start, a_len, a_loc, a_scaling
        self.adapter_dirs, self.idx_map = directories, idx_map

    # @calculate_time(show=True, min_cost_ms=0)
    def offload_adapters(self, reserve_adapter_dirs):
        if set(self.adapter_dirs).issubset(reserve_adapter_dirs):
            print(f"offload 0 adapters, {len(self.adapter_dirs)} remains")
            return
        if len(reserve_adapter_dirs) == 0:
            print(f"offload {len(self.adapter_dirs)} adapters, 0 remains")
            self.mem_manager.free(self.a_loc)
            self.adapter_dirs=[]
            self.a_loc=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_start=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_len=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_scaling=torch.empty(0, dtype=torch.float16, device="cuda")
            self.idx_map={}
            return

        # mark_start("offload scan")
        remove_ind = []
        left_ind = []
        new_adapter_dirs = []
        self.idx_map = {}
        for i, adapter_dir in enumerate(self.adapter_dirs):
            if (adapter_dir not in reserve_adapter_dirs and
                (adapter_dir not in self.prefetch_tag or
                 self.prefetch_tag[adapter_dir] != self.cur_tag)):
                remove_ind.append(self.a_loc[self.a_start[i]:self.a_start[i] + self.a_len[i]])
            else:
                left_ind.append(i)
                self.idx_map[adapter_dir] = len(new_adapter_dirs)
                new_adapter_dirs.append(adapter_dir)
        if len(remove_ind) == 0:
            return
        # mark_end("offload scan")
        self.adapter_dirs = new_adapter_dirs
        tot_size = torch.sum(self.a_len[left_ind]).item()
        print(f"offload {len(remove_ind)} adapters, {len(left_ind)} remains")

        # mark_start("offload cat")
        remove_ind = torch.cat(remove_ind)
        # mark_end("offload cat")
        # release memory
        # mark_start("offload free mem manager")
        self.mem_manager.free(remove_ind)
        # mark_end("offload free mem manager")
        
        # reset indexing
        # mark_start("offload torch.empty")
        new_a_len = torch.empty(len(left_ind), dtype=torch.long, device="cuda")
        new_a_start = torch.empty(len(left_ind), dtype=torch.long, device="cuda")
        new_a_scaling = torch.empty(len(left_ind), dtype=torch.float16, device="cuda")
        new_a_loc = torch.empty(tot_size, dtype=torch.long, device="cuda")
        # mark_end("offload torch.empty")

        new_a_len[:] = self.a_len[left_ind]
        new_a_start[0] = 0
        new_a_start[1:] = torch.cumsum(new_a_len, dim=0)[:-1]
        new_a_scaling[:] = self.a_scaling[left_ind]
        # mark_start("offload a_loc update")
        launch_var_len_copy_triton(self.a_start[left_ind], new_a_len,
                                   self.a_loc, new_a_start, new_a_loc)
        # mark_end("offload a_loc update")

        self.a_start = new_a_start
        self.a_len = new_a_len
        self.a_loc = new_a_loc
        self.a_scaling = new_a_scaling

        # print(f"current adapters on batch (offloaded {len(remove_ind)})",
        #       len(self.adapter_dirs), self.adapter_dirs)
        # print(self.mem_manager.can_use_mem_size_suffix // 4 / 32)


@dataclass
class StreamedInferAdapter(InferAdapter):
    # Entries remain pending until all layers are visible to query prefill.
    pending_weights: Dict = field(default_factory=dict)
    layout: str = "streamed"
    contiguous_allocations: int = 0
    fragmented_allocations: int = 0
    host_adapters: Dict = field(default_factory=dict)

    def reserve_adapter_slots(self, new_adapters):
        if self.layout not in V1CACHE_LAYOUTS or not new_adapters:
            return super().reserve_adapter_slots(new_adapters)

        lengths = [4 * adapter.r for adapter in new_adapters]
        physical_locations, logical_locations = [], []
        contiguous_count = 0
        try:
            for length in lengths:
                contiguous = self.mem_manager.alloc_contiguous(length)
                if contiguous is None:
                    pages = self.mem_manager.alloc(length)
                    if pages is None:
                        raise RuntimeError("not enough paging slots for adapter weights")
                else:
                    pages = contiguous[0]
                    contiguous_count += 1
                physical_locations.append(pages)
                if self.layout in PACKED_V1CACHE_LAYOUTS:
                    # The DMA reads K,V,Q,O in physical order. The kernels and eviction
                    # keep using the same logical Q,K,V,O page table as other layouts.
                    k, v, q, o = pages.chunk(4)
                    logical_locations.extend((q, k, v, o))
                else:
                    logical_locations.append(pages)
            self._install_adapter_slots(new_adapters, lengths, logical_locations)
        except Exception:
            for pages in physical_locations:
                self.mem_manager.free(pages)
            raise
        self.contiguous_allocations += contiguous_count
        self.fragmented_allocations += len(new_adapters) - contiguous_count
        return physical_locations

    def load_adapters(self, adapters, prefetch=False):
        new = {a.lora_dir: a for a in adapters if a is not None and a.lora_dir not in self.idx_map}
        locations = self.reserve_adapter_slots(list(new.values()))
        self.pending_weights.update((d, (new[d], loc)) for d, loc in zip(new, locations))
        if self.layout in TOPPINGS_LAYOUTS:
            # A prefix miss can occur after the adapter weights have already reached the GPU.
            self.host_adapters.update(new)

    def offload_adapters(self, reserve_adapter_dirs):
        super().offload_adapters(reserve_adapter_dirs)
        self.pending_weights = {d: w for d, w in self.pending_weights.items() if d in self.idx_map}
        if self.host_adapters:
            self.host_adapters = {d: a for d, a in self.host_adapters.items() if d in self.idx_map}


@dataclass
class LayerSerialBingxingAdapter(StreamedInferAdapter):
    """The active adapter owns both its weight pages and its all-layer compact MiniKV."""
    prefix_len: int = 0
    mini_pages: Dict = field(default_factory=dict)

    def load_adapters(self, adapters, prefetch=False):
        new = {a.lora_dir: a for a in adapters if a is not None and a.lora_dir not in self.idx_map}
        if not new:
            return
        counts = [mini_kv_slots(self.prefix_len, a.r, self.mem_manager.cell_size) for a in new.values()]
        slots = self.mem_manager.alloc(sum(counts))
        try:
            pages = dict(zip(new, slots.split(counts)))
            super().load_adapters(new.values(), prefetch=prefetch)
        except Exception:
            self.mem_manager.free(slots)
            raise
        self.mini_pages.update(pages)

    def offload_adapters(self, reserve_adapter_dirs):
        super().offload_adapters(reserve_adapter_dirs)
        for directory in self.mini_pages.keys() - self.idx_map.keys():
            self.mem_manager.free(self.mini_pages.pop(directory))


def create_paged_infer_adapter(pool, stream, mode, layout, prefix_len):
    if mode == LAYER_SERIAL_BINGXING:
        return LayerSerialBingxingAdapter.init(pool, stream, layout=layout, prefix_len=prefix_len)
    if layout != "resident":
        return StreamedInferAdapter.init(pool, stream, layout=layout)
    return InferAdapter.init(pool, stream)


import triton
import triton.language as tl


@triton.jit
def var_len_copy_kernel_triton(old_a_start, old_a_len, old_a_location, new_a_start, new_a_location,
                               BLOCK_SIZE: tl.constexpr):
    a_id = tl.program_id(0)
    length = tl.load(old_a_len + a_id)
    old_start = tl.load(old_a_start + a_id)
    new_start = tl.load(new_a_start + a_id)
    old_offset = tl.arange(0, BLOCK_SIZE)
    new_offset = tl.arange(0, BLOCK_SIZE)
    for i in range(0, length, BLOCK_SIZE):
        v = tl.load(old_a_location + old_start + i + old_offset, mask=old_offset < length)
        tl.store(new_a_location + new_start + i + new_offset, v, mask=new_offset < length)


def launch_var_len_copy_triton(old_a_start, old_a_len, old_location, new_a_start, new_a_location):
    BLOCK_SIZE = 256
    grid_size = (len(old_a_start),)

    var_len_copy_kernel_triton[grid_size](
        old_a_start, old_a_len, old_location, new_a_start, new_a_location, BLOCK_SIZE)


"""
from cupyx import jit
import cupy
import torch


@jit.rawkernel()
def var_len_copy_kernel(old_a_start, old_a_len, old_a_location, new_a_start, new_a_location,
                        BLOCK_SIZE):
    a_id = jit.blockIdx.x
    t_id = jit.threadIdx.x
    for i in range(t_id, old_a_len[a_id], BLOCK_SIZE):
        new_a_location[new_a_start[a_id] + i] = old_a_location[old_a_start[a_id] + i]


def launch_var_len_copy(old_a_start, old_a_len, old_location, new_a_start, new_a_location):
    BLOCK_SIZE = 128
    print(BLOCK_SIZE)
    grid_size = (len(old_a_start),)
    assert len(old_a_start) == len(new_a_start) == len(old_a_len)
    block_size = (BLOCK_SIZE,)

    var_len_copy_kernel(grid_size, block_size,
        (cupy.asarray(old_a_start),
         cupy.asarray(old_a_len),
         cupy.asarray(old_location),
         cupy.asarray(new_a_start),
         cupy.asarray(new_a_location),
         BLOCK_SIZE))
"""
