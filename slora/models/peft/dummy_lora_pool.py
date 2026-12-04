"""Bound the pinned storage of generated FP16 adapters while preserving logical IDs."""

from collections import defaultdict
from itertools import cycle

import torch


def allocate_dummy_lora_pool(ranks, config, cap_bytes):
    """Return (packed CPU layer views, needs initialization) for each logical adapter."""
    layers = config["num_hidden_layers"]
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    if layers <= 0 or heads <= 0 or hidden <= 0 or hidden % heads or any(r <= 0 for r in ranks):
        raise ValueError("invalid dummy LoRA dimensions")
    if cap_bytes <= 0:
        raise ValueError("dummy LoRA host budget must be positive")

    # The CUDA pinned allocator rounds each allocation up to a power of two.
    # Partition the budget into such blocks and keep each layer contiguous for DMA.
    elements = cap_bytes // 2
    limits = [1 << bit for bit in reversed(range(elements.bit_length())) if elements & (1 << bit)]
    used = [0] * len(limits)
    spans = {}
    owners = defaultdict(list)
    first = {}
    for i, rank in enumerate(ranks):
        first.setdefault(rank, i)
    # Reserve one copy of every shape before filling spare capacity in adapter order.
    order = sorted(first.values(), key=lambda i: ranks[i], reverse=True)
    order.extend(i for i, rank in enumerate(ranks) if i != first[rank])
    for i in order:
        rank = ranks[i]
        per_layer = 8 * rank * hidden
        room = [(limit - offset) // per_layer for limit, offset in zip(limits, used)]
        if sum(room) < layers:
            if not owners[rank]:
                raise ValueError(f"dummy LoRA host budget cannot fit one adapter of each rank (rank {rank})")
            continue
        spans[i] = []
        owners[rank].append(i)
        remaining = layers
        for block, available in enumerate(room):
            count = min(remaining, available)
            if count:
                spans[i].append((block, used[block], count))
                used[block] += count * per_layer
                remaining -= count
            if not remaining:
                break

    sizes = [1 << (n - 1).bit_length() if n else 0 for n in used]
    blocks = [torch.empty(n, dtype=torch.float16, device="cpu", pin_memory=True) if n else None for n in sizes]
    views = {}
    for i, chunks in spans.items():
        rank = ranks[i]
        layer_views = []
        for block, offset, count in chunks:
            part = blocks[block].narrow(0, offset, count * 8 * rank * hidden)
            layer_views.extend(part.view(count, 2, 4 * rank, heads, hidden // heads).unbind())
        views[i] = tuple(layer_views)
    reuse = {rank: cycle(ids) for rank, ids in owners.items()}
    print(f"Dummy LoRA host pool: logical={len(ranks)} physical={len(views)} "
          f"reserved_bytes={2 * sum(sizes)} cap_bytes={cap_bytes}", flush=True)
    return [(views[i], True) if i in views else (views[next(reuse[rank])], False)
            for i, rank in enumerate(ranks)]
