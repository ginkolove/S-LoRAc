"""Build final prefix K with RoPE on the low-rank delta and an already-rotated BaseK."""

import torch
import triton
import triton.language as tl

from slora.common.lowra_reconstruct import _load_packed_b, _load_paged_mini


@triton.jit
def _rotate_add_base(BASE, OUT, LOCS, BASE_LOCS, COS, SIN, FIRST_ROW, PAGED_BASE: tl.constexpr,
                     P: tl.constexpr, E: tl.constexpr, D: tl.constexpr,
                     BLOCK_P: tl.constexpr):
    rows = FIRST_ROW + tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    head = tl.program_id(1)
    adapter = tl.program_id(2)
    half = tl.arange(0, D // 2)
    locations = tl.load(LOCS + adapter * P + rows, mask=rows < P, other=0)
    offsets = head * D + half
    first = tl.load(OUT + locations[:, None] * E + offsets[None, :],
                    mask=rows[:, None] < P, other=0).to(tl.float32)
    second = tl.load(OUT + locations[:, None] * E + offsets[None, :] + D // 2,
                     mask=rows[:, None] < P, other=0).to(tl.float32)
    c = tl.load(COS + rows[:, None] * (D // 2) + half[None, :],
                mask=rows[:, None] < P, other=0).to(tl.float32)
    s = tl.load(SIN + rows[:, None] * (D // 2) + half[None, :],
                mask=rows[:, None] < P, other=0).to(tl.float32)
    base_rows = rows
    if PAGED_BASE:
        base_rows = tl.load(BASE_LOCS + rows, mask=rows < P, other=0)
    base_first = tl.load(BASE + base_rows[:, None] * E + offsets[None, :],
                         mask=rows[:, None] < P, other=0).to(tl.float32)
    base_second = tl.load(BASE + base_rows[:, None] * E + offsets[None, :] + D // 2,
                          mask=rows[:, None] < P, other=0).to(tl.float32)
    # One program owns both halves, so its in-place stores cannot race readers.
    tl.store(OUT + locations[:, None] * E + offsets[None, :],
             base_first + (first * c - second * s), mask=rows[:, None] < P)
    tl.store(OUT + locations[:, None] * E + offsets[None, :] + D // 2,
             base_second + (first * s + second * c), mask=rows[:, None] < P)


@triton.jit
def _reconstruct_paged_k_rope(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS,
                              RANK_LENS, SCALINGS, COS, SIN, FIRST_ROW, P: tl.constexpr,
                              E: tl.constexpr, HALF_HEAD: tl.constexpr, MINI_PAGES: tl.constexpr,
                              MAX_RANK: tl.constexpr, PAGED_BASE: tl.constexpr,
                              BLOCK_P: tl.constexpr, BLOCK_PAIRS: tl.constexpr, BLOCK_R: tl.constexpr):
    adapter = tl.program_id(0)
    rows = FIRST_ROW + tl.program_id(1) * BLOCK_P + tl.arange(0, BLOCK_P)
    pairs = tl.program_id(2) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
    # Own both halves of each rotary pair, even when the tile spans multiple heads.
    half_cols = pairs % HALF_HEAD
    left_cols = (pairs // HALF_HEAD) * (2 * HALF_HEAD) + half_cols
    right_cols = left_cols + HALF_HEAD
    rank_len = tl.load(RANK_LENS + adapter)
    scaling = tl.load(SCALINGS + adapter)
    mini_pages = MINI_LOCS + adapter * MINI_PAGES
    b_pages = B_LOCS + adapter * MAX_RANK
    acc_left = tl.zeros((BLOCK_P, BLOCK_PAIRS), tl.float32)
    acc_right = tl.zeros((BLOCK_P, BLOCK_PAIRS), tl.float32)
    for start in range(0, MAX_RANK, BLOCK_R):
        ranks = start + tl.arange(0, BLOCK_R)
        mini = _load_paged_mini(MINI, mini_pages, rows, ranks, rank_len, P, E)
        b_left = _load_packed_b(B, b_pages, ranks, left_cols, rank_len, E)
        b_right = _load_packed_b(B, b_pages, ranks, right_cols, rank_len, E)
        acc_left += tl.dot(mini, b_left)
        acc_right += tl.dot(mini, b_right)

    # Preserve the FP16 delta-K rounding of the split kernels, entirely in registers.
    left = (acc_left * scaling).to(tl.float16).to(tl.float32)
    right = (acc_right * scaling).to(tl.float16).to(tl.float32)
    valid = (rows[:, None] < P) & (pairs[None, :] < E // 2)
    angles = rows[:, None] * HALF_HEAD + half_cols[None, :]
    c = tl.load(COS + angles, mask=valid, other=0.0).to(tl.float32)
    s = tl.load(SIN + angles, mask=valid, other=0.0).to(tl.float32)
    base_rows = rows
    if PAGED_BASE:
        base_rows = tl.load(BASE_LOCS + rows, mask=rows < P, other=0)
    base_ptrs = BASE + base_rows[:, None] * E + left_cols[None, :]
    base_left = tl.load(base_ptrs, mask=valid, other=0.0).to(tl.float32)
    base_right = tl.load(base_ptrs + HALF_HEAD, mask=valid, other=0.0).to(tl.float32)
    dest = tl.load(LOCS + adapter * P + rows, mask=rows < P, other=0)
    out_ptrs = OUT + dest[:, None] * E + left_cols[None, :]
    tl.store(out_ptrs, base_left + (left * c - right * s), mask=valid)
    tl.store(out_ptrs + HALF_HEAD, base_right + (left * s + right * c), mask=valid)


def _prefix_rope_shape(base, out, locations, cos, sin, base_slot_ids):
    base_rows, heads, dim = base.shape
    prefix = base_rows if base_slot_ids is None else base_slot_ids.numel()
    if dim < 16 or dim & (dim - 1) or cos.shape != (prefix, dim // 2) or cos.shape != sin.shape:
        raise ValueError("invalid prefix RoPE dimensions")
    if locations.ndim != 2 or locations.shape[1] != prefix or out.shape[1:] != (heads, dim):
        raise ValueError("invalid reconstructed prefix addresses or K shape")
    tensors = (base, out, locations, cos, sin)
    if any(not t.is_cuda or not t.is_contiguous() or t.device != base.device for t in tensors):
        raise ValueError("prefix key RoPE requires contiguous CUDA tensors on one device")
    if any(t.dtype != torch.float16 for t in (base, out, cos, sin)):
        raise ValueError("prefix key RoPE currently requires FP16")
    return prefix, heads, dim


@torch.no_grad()
def reconstruct_paged_k_rope(base, mini, b_buffer, out, metadata, mini_slot_ids, cos, sin, *,
                             first_row=0, base_slot_ids=None):
    prefix, heads, dim = _prefix_rope_shape(base, out, metadata.prefix_locs, cos, sin, base_slot_ids)
    width = heads * dim
    # Share MiniK across both halves of a head. Keep the rank reduction tiled
    # by 32 as in the separate reconstruction kernel.
    block_p = min(128, max(16, triton.next_power_of_2(prefix - first_row)))
    block_pairs = min(64, max(16, dim // 2))
    grid = (metadata.prefix_locs.shape[0], triton.cdiv(prefix - first_row, block_p),
            triton.cdiv(width // 2, block_pairs))
    _reconstruct_paged_k_rope[grid](
        base, mini, b_buffer, out, metadata.prefix_locs, mini_slot_ids, metadata.k_b_locs,
        metadata.prefix_locs if base_slot_ids is None else base_slot_ids, metadata.rank_lens,
        metadata.scalings, cos, sin, first_row, P=prefix, E=width, HALF_HEAD=dim // 2,
        MINI_PAGES=mini_slot_ids.stride(0), MAX_RANK=metadata.k_b_locs.shape[1],
        PAGED_BASE=base_slot_ids is not None, BLOCK_P=block_p, BLOCK_PAIRS=block_pairs,
        BLOCK_R=32, num_warps=8 if block_p == 128 else 4, num_stages=2)


@torch.no_grad()
def rotate_delta_k_add_base(base, out, locations, cos, sin, first_row=0, base_slot_ids=None):
    prefix, heads, dim = _prefix_rope_shape(base, out, locations, cos, sin, base_slot_ids)
    _rotate_add_base[(triton.cdiv(prefix - first_row, 32), heads, locations.shape[0])](
        base, out, locations, locations if base_slot_ids is None else base_slot_ids, cos, sin, first_row,
        PAGED_BASE=base_slot_ids is not None, P=prefix, E=heads * dim, D=dim,
        BLOCK_P=32, num_warps=4, num_stages=1)
