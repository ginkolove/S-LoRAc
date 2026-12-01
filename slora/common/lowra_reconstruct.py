import torch
import triton
import triton.language as tl


@triton.jit
def _load_paged_mini(MINI, MINI_LOCS, rows, ranks, rank_len, P: tl.constexpr, E: tl.constexpr):
    valid = (rows[:, None] < P) & (ranks[None, :] < rank_len)
    flat = rows[:, None] * rank_len + ranks[None, :]
    pages = tl.load(MINI_LOCS + flat // E, mask=valid, other=0)
    return tl.load(MINI + pages * E + flat % E, mask=valid, other=0.0)


@triton.jit
def _load_packed_b(B_BUFFER, B_LOCS, ranks, columns, rank_len, E: tl.constexpr):
    # S-LoRA stores HF B[E,rank] row-major across rank physical slots.
    flat = columns[None, :] * rank_len + ranks[:, None]
    valid = (ranks[:, None] < rank_len) & (columns[None, :] < E)
    pages = tl.load(B_LOCS + flat // E, mask=valid, other=0)
    return tl.load(B_BUFFER + pages * E + flat % E, mask=valid, other=0.0)


@triton.jit
def _lowra_reconstruct_kernel(
    BASE,
    MINI,
    B_BUFFER,
    OUT_BUFFER,
    PREFIX_LOCS,
    MINI_LOCS,
    BASE_LOCS,
    B_LOCS,
    RANK_STARTS,
    RANK_LENS,
    SCALINGS,
    FIRST_ROW,
    P: tl.constexpr,
    R_TOTAL: tl.constexpr,
    E: tl.constexpr,
    MAX_RANK: tl.constexpr,
    B_PACKED: tl.constexpr,
    ADD_BASE: tl.constexpr,
    PACKED_MINI_SIDE: tl.constexpr,
    MINI_PAGES: tl.constexpr,
    MINI_TOKEN_ROWS: tl.constexpr,
    PAGED_BASE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    lora_pid = tl.program_id(0)
    p_block = tl.program_id(1)
    e_block = tl.program_id(2)

    p_offsets = FIRST_ROW + p_block * BLOCK_M + tl.arange(0, BLOCK_M)
    e_offsets = e_block * BLOCK_N + tl.arange(0, BLOCK_N)
    r_offsets = tl.arange(0, BLOCK_R)

    rank_start = tl.load(RANK_STARTS + lora_pid)
    rank_len = tl.load(RANK_LENS + lora_pid)
    scaling = tl.load(SCALINGS + lora_pid)

    if MINI_TOKEN_ROWS:
        slot = tl.load(MINI_LOCS + lora_pid * MINI_PAGES + p_offsets, mask=p_offsets < P, other=0)
        mini_rows = MINI + slot * E
    elif PACKED_MINI_SIDE >= 0:
        # The streamed packet contains each adapter's [K,V] pair of [P, rank] matrices.
        mini_rows = MINI + P * (2 * rank_start + PACKED_MINI_SIDE * rank_len) + p_offsets * rank_len
    else:
        mini_rows = MINI + p_offsets * R_TOTAL + rank_start
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for r_base in range(0, MAX_RANK, BLOCK_R):
        r = r_base + r_offsets
        if MINI_PAGES and not MINI_TOKEN_ROWS:
            mini = _load_paged_mini(MINI, MINI_LOCS + lora_pid * MINI_PAGES, p_offsets, r, rank_len, P, E)
        else:
            valid_mini = (p_offsets[:, None] < P) & (r[None, :] < rank_len)
            mini = tl.load(mini_rows[:, None] + r[None, :], mask=valid_mini, other=0.0)
        if B_PACKED:
            b = _load_packed_b(B_BUFFER, B_LOCS + lora_pid * MAX_RANK, r, e_offsets, rank_len, E)
        else:
            b_rows = tl.load(B_LOCS + lora_pid * MAX_RANK + r, mask=r < rank_len, other=0)
            b = tl.load(B_BUFFER + b_rows[:, None] * E + e_offsets[None, :],
                        mask=(r[:, None] < rank_len) & (e_offsets[None, :] < E), other=0.0)
        acc += tl.dot(mini, b)

    base_rows = p_offsets
    if PAGED_BASE:
        base_rows = tl.load(BASE_LOCS + p_offsets, mask=p_offsets < P, other=0)
    base = tl.load(
        BASE + base_rows[:, None] * E + e_offsets[None, :],
        mask=(p_offsets[:, None] < P) & (e_offsets[None, :] < E),
        other=0.0,
    )
    out = base + acc * scaling if ADD_BASE else acc * scaling

    out_rows = tl.load(
        PREFIX_LOCS + lora_pid * P + p_offsets,
        mask=p_offsets < P,
        other=0,
    )
    tl.store(
        OUT_BUFFER + out_rows[:, None] * E + e_offsets[None, :],
        out,
        mask=(p_offsets[:, None] < P) & (e_offsets[None, :] < E),
    )


@torch.no_grad()
def lowra_reconstruct_batched(
    base,
    mini,
    b_buffer,
    out_buffer,
    prefix_locs,
    b_locs,
    rank_starts,
    rank_lens,
    scalings,
    b_packed=False,
    add_base=True,
    packed_mini_side=None,
    mini_slot_ids=None,
    mini_token_rows=False,
    first_row=0,
    base_slot_ids=None,
):
    if prefix_locs.shape[0] == 0:
        return

    P = base.shape[0] if base_slot_ids is None else base_slot_ids.numel()
    E = base.shape[1]
    R_TOTAL = mini.shape[1]
    max_rank = b_locs.shape[1]

    block_m = 16
    block_n = 32
    block_r = 32
    grid = (
        prefix_locs.shape[0],
        triton.cdiv(P - first_row, block_m),
        triton.cdiv(E, block_n),
    )
    _lowra_reconstruct_kernel[grid](
        base,
        mini,
        b_buffer,
        out_buffer,
        prefix_locs,
        prefix_locs if mini_slot_ids is None else mini_slot_ids,
        prefix_locs if base_slot_ids is None else base_slot_ids,
        b_locs,
        rank_starts,
        rank_lens,
        scalings,
        first_row,
        P=P,
        R_TOTAL=R_TOTAL,
        E=E,
        MAX_RANK=max_rank,
        B_PACKED=b_packed,
        ADD_BASE=add_base,
        PACKED_MINI_SIDE=-1 if packed_mini_side is None else packed_mini_side,
        MINI_PAGES=0 if mini_slot_ids is None else mini_slot_ids.stride(0),
        MINI_TOKEN_ROWS=mini_token_rows,
        PAGED_BASE=base_slot_ids is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=3,
    )
