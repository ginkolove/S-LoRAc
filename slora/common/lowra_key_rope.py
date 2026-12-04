"""Paged prefix reconstruction with optional RoPE on the low-rank K delta."""

import torch
import triton
import triton.language as tl

from slora.common.lowra_reconstruct import _load_packed_b, _load_paged_mini


# A100 K (RoPE pairs) and V tiles: token rows, columns, reduction width, warps.
# Rank 8 uses the existing zero mask on the upper half of the FP16 dot tile.
_SMALL_RANK_PAGED_TILES = {
    8: ((32, 64, 16, 2), (32, 256, 16, 4)),
    16: ((64, 64, 16, 4), (64, 256, 16, 8)),
}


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
def _packed_row_addresses(pages, rows, row_count: tl.constexpr, E: tl.constexpr, R: tl.constexpr):
    # When R divides E, an entire row of Mini[P,R] or HF B[E,R] fits in one slot.
    rows_per_slot = E // R
    slots = tl.load(pages + rows // rows_per_slot, mask=rows < row_count, other=0)
    return slots * E + (rows % rows_per_slot) * R


@triton.jit
def _paged_projection_tile(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS,
                           RANK_LENS, SCALINGS, COS, SIN, adapter, p_tile, n_tile, FIRST_ROW,
                           P: tl.constexpr, E: tl.constexpr, HALF_HEAD: tl.constexpr,
                           MINI_PAGES: tl.constexpr, MAX_RANK: tl.constexpr, PAGED_BASE: tl.constexpr,
                           ROTATE: tl.constexpr, ALIGNED_RANK: tl.constexpr,
                           BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    rows = FIRST_ROW + p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
    columns = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    if ROTATE:
        # A program owns both halves of each RoPE pair.
        half_cols = columns % HALF_HEAD
        left_cols = (columns // HALF_HEAD) * (2 * HALF_HEAD) + half_cols
        right_cols = left_cols + HALF_HEAD
    else:
        left_cols = columns
    rank_len = tl.load(RANK_LENS + adapter)
    scaling = tl.load(SCALINGS + adapter)
    mini_pages = MINI_LOCS + adapter * MINI_PAGES
    b_pages = B_LOCS + adapter * MAX_RANK
    if ALIGNED_RANK:
        mini_rows = _packed_row_addresses(mini_pages, rows, P, E, MAX_RANK)
        b_rows = _packed_row_addresses(b_pages, left_cols, E, E, MAX_RANK)
        if ROTATE:
            b_right_rows = _packed_row_addresses(b_pages, right_cols, E, E, MAX_RANK)
    acc_left = tl.zeros((BLOCK_P, BLOCK_N), tl.float32)
    if ROTATE:
        acc_right = tl.zeros((BLOCK_P, BLOCK_N), tl.float32)
    for start in range(0, MAX_RANK, BLOCK_R):
        ranks = start + tl.arange(0, BLOCK_R)
        if ALIGNED_RANK:
            mini = tl.load(MINI + mini_rows[:, None] + ranks[None, :],
                           mask=(rows[:, None] < P) & (ranks[None, :] < MAX_RANK), other=0.0)
            b_left = tl.trans(tl.load(B + b_rows[:, None] + ranks[None, :],
                                      mask=(left_cols[:, None] < E) & (ranks[None, :] < MAX_RANK), other=0.0))
            if ROTATE:
                b_right = tl.trans(tl.load(B + b_right_rows[:, None] + ranks[None, :],
                                           mask=(right_cols[:, None] < E) & (ranks[None, :] < MAX_RANK), other=0.0))
        else:
            mini = _load_paged_mini(MINI, mini_pages, rows, ranks, rank_len, P, E)
            b_left = _load_packed_b(B, b_pages, ranks, left_cols, rank_len, E)
            if ROTATE:
                b_right = _load_packed_b(B, b_pages, ranks, right_cols, rank_len, E)
        acc_left += tl.dot(mini, b_left)
        if ROTATE:
            acc_right += tl.dot(mini, b_right)
    valid = (rows[:, None] < P) & (left_cols[None, :] < E)
    base_rows = rows
    if PAGED_BASE:
        base_rows = tl.load(BASE_LOCS + rows, mask=rows < P, other=0)
    base_ptrs = BASE + base_rows[:, None] * E + left_cols[None, :]
    base_left = tl.load(base_ptrs, mask=valid, other=0.0).to(tl.float32)
    dest = tl.load(LOCS + adapter * P + rows, mask=rows < P, other=0)
    out_ptrs = OUT + dest[:, None] * E + left_cols[None, :]
    if ROTATE:
        # Match split K's FP16 intermediate rounding before the FP32 rotary transform.
        left = (acc_left * scaling).to(tl.float16).to(tl.float32)
        right = (acc_right * scaling).to(tl.float16).to(tl.float32)
        angles = rows[:, None] * HALF_HEAD + half_cols[None, :]
        c = tl.load(COS + angles, mask=valid, other=0.0).to(tl.float32)
        s = tl.load(SIN + angles, mask=valid, other=0.0).to(tl.float32)
        base_right = tl.load(base_ptrs + HALF_HEAD, mask=valid, other=0.0).to(tl.float32)
        tl.store(out_ptrs, base_left + (left * c - right * s), mask=valid)
        tl.store(out_ptrs + HALF_HEAD, base_right + (left * s + right * c), mask=valid)
    else:
        tl.store(out_ptrs, base_left + acc_left * scaling, mask=valid)


@triton.jit
def _reconstruct_paged_k_rope(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS,
                              RANK_LENS, SCALINGS, COS, SIN, FIRST_ROW, P: tl.constexpr,
                              E: tl.constexpr, HALF_HEAD: tl.constexpr, MINI_PAGES: tl.constexpr,
                              MAX_RANK: tl.constexpr, PAGED_BASE: tl.constexpr,
                              BLOCK_P: tl.constexpr, BLOCK_PAIRS: tl.constexpr, BLOCK_R: tl.constexpr):
    _paged_projection_tile(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS, RANK_LENS,
                           SCALINGS, COS, SIN, tl.program_id(0), tl.program_id(1), tl.program_id(2),
                           FIRST_ROW, P, E, HALF_HEAD, MINI_PAGES, MAX_RANK, PAGED_BASE, True, False,
                           BLOCK_P, BLOCK_PAIRS, BLOCK_R)


@triton.jit(do_not_specialize=["COUNT"])
def _bounded_paged_projection(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS,
                              RANK_LENS, SCALINGS, COS, SIN, COUNT, FIRST_ROW, P: tl.constexpr,
                              E: tl.constexpr, HALF_HEAD: tl.constexpr, MINI_PAGES: tl.constexpr,
                              MAX_RANK: tl.constexpr, PAGED_BASE: tl.constexpr, ROTATE: tl.constexpr,
                              ALIGNED_RANK: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_R: tl.constexpr):
    n_tiles = tl.cdiv(E // 2 if ROTATE else E, BLOCK_N)
    p_tiles = tl.cdiv(P - FIRST_ROW, BLOCK_P)
    # Visit the same BaseKV rows across adapters while they can still be in L2.
    for tile in range(tl.program_id(0), COUNT * p_tiles * n_tiles, tl.num_programs(0)):
        row_adapter = tile // n_tiles
        _paged_projection_tile(BASE, MINI, B, OUT, LOCS, MINI_LOCS, B_LOCS, BASE_LOCS, RANK_LENS,
                               SCALINGS, COS, SIN, row_adapter % COUNT, row_adapter // COUNT,
                               tile % n_tiles, FIRST_ROW, P, E, HALF_HEAD, MINI_PAGES, MAX_RANK,
                               PAGED_BASE, ROTATE, ALIGNED_RANK, BLOCK_P, BLOCK_N, BLOCK_R)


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
def reconstruct_paged_bounded(base, mini, b_buffer, out, metadata, mini_slot_ids, b_locs, workers, *,
                              uniform_rank, tuning_rank=64, cos=None, sin=None, first_row=0, base_slot_ids=None):
    """One K or V launch with a capped grid, reading compact MiniKV and packed HF B pages."""
    count, prefix = metadata.prefix_locs.shape
    _, heads, dim = base.shape
    width = heads * dim
    max_rank = b_locs.shape[1]
    rotate = cos is not None
    if workers <= 0 or not 0 <= first_row <= prefix:
        raise ValueError("invalid worker limit or starting row for bounded paged reconstruction")
    if rotate:
        _prefix_rope_shape(base, out, metadata.prefix_locs, cos, sin, base_slot_ids)
    if not count or first_row == prefix:
        return
    if tuning_rank in _SMALL_RANK_PAGED_TILES and uniform_rank and max_rank == tuning_rank:
        k_tile, v_tile = _SMALL_RANK_PAGED_TILES[tuning_rank]
        if width == 4096:
            v_tile = (32, 128, 16, 4)
        block_p, block_n, block_r, warps = k_tile if rotate else v_tile
    elif tuning_rank == 32:
        # The fused K tile counts rotary pairs. V counts ordinary output columns.
        block_p, block_n, block_r, warps = (128, 64, 16, 4) if rotate else (64, 256, 32, 8)
    else:
        block_p, block_n, warps = (64 if rotate else 128), 64, 4
        block_r = min(64, max(16, triton.next_power_of_2(max_rank)))
    columns = width // 2 if rotate else width
    tiles = count * triton.cdiv(prefix - first_row, block_p) * triton.cdiv(columns, block_n)
    _bounded_paged_projection[(min(workers, tiles),)](
        base, mini, b_buffer, out, metadata.prefix_locs, mini_slot_ids, b_locs,
        metadata.prefix_locs if base_slot_ids is None else base_slot_ids,
        metadata.rank_lens, metadata.scalings, cos if rotate else base, sin if rotate else base,
        count, first_row, P=prefix, E=width, HALF_HEAD=dim // 2, MINI_PAGES=mini_slot_ids.stride(0),
        MAX_RANK=max_rank, PAGED_BASE=base_slot_ids is not None, ROTATE=rotate,
        ALIGNED_RANK=uniform_rank and width % max_rank == 0,
        BLOCK_P=block_p, BLOCK_N=block_n, BLOCK_R=block_r, num_warps=warps, num_stages=1)


@torch.no_grad()
def rotate_delta_k_add_base(base, out, locations, cos, sin, first_row=0, base_slot_ids=None):
    prefix, heads, dim = _prefix_rope_shape(base, out, locations, cos, sin, base_slot_ids)
    _rotate_add_base[(triton.cdiv(prefix - first_row, 32), heads, locations.shape[0])](
        base, out, locations, locations if base_slot_ids is None else base_slot_ids, cos, sin, first_row,
        PAGED_BASE=base_slot_ids is not None, P=prefix, E=heads * dim, D=dim,
        BLOCK_P=32, num_warps=4, num_stages=1)
