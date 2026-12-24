"""Batched indexed attention for Qwen4 prefill: the oracle's ``indexed_attention`` at a host
position, without its dense (tokens, keys) scores.

A query at position ``p`` sees the tokens of its top ``index_budget / index_group`` complete
key groups (group ``g`` is complete for ``p`` iff ``(g + 1) * index_group <= p + 1``) plus
those of its own incomplete group. While ``p`` has at most that many complete groups it sees
every earlier token, so those rows run dense causal attention (flash SDPA) and skip the indexer.
Later rows score the visible groups with GEMMs over slabs of rows whose fp32 head dot products
fit in ``SCORE_SLAB_BYTES`` (512 MiB; a short prompt's slab may hold every group). They attend
to the selected groups with Attention Gym's ``paged_sparse_decode``. Its shared-source window
adds the incomplete group; it reads the position-indexed KV caches through page views, without
copies. No (tokens, keys) attention scores are materialized.

Numerics differ from the oracle's eager attention in summation order and in the softmax: HF
rounds normalized probabilities to bf16 before the value GEMM, while the tiled kernels round
each tile's unnormalized exponentials, rescale the running sums online and normalize at the
end. They also differ in tie-breaking: a group whose ReLU'd dot products all vanish scores
exactly zero, and ATen's top-k may keep different tied groups than HF's. Sorting the chosen IDs
fixes the attention reduction order for that set; repeatability on the pinned stack is tested,
not a cross-version tie policy.
"""

import math

import torch
import torch.nn.functional as F
from attn_gym.sparse import PagedKV, paged_sparse_decode
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right

from .fast import PREFILL_COMPILE_OPTIONS, compile_rows
from .ref import IndexedAttention, Qwen4Cache, Qwen4Config, pool_index_groups, rms_norm, rope

PAGE = 64  # positions per page of the KV cache views
SCORE_SLAB_BYTES = 1 << 29  # bound on one slab's fp32 (rows, index_heads, groups) dot products


def page_size(capacity: int) -> int:
    """The largest page of at most ``PAGE`` entries that tiles ``capacity`` exactly."""
    return math.gcd(capacity, PAGE)


def page_table(entries: int, page: int, device: torch.device) -> torch.Tensor:
    """int32 (1, pages) identity table covering the first ``entries`` entries."""
    return torch.arange(max(1, math.ceil(entries / page)), device=device, dtype=torch.int32)[None]


def sequence(count: int, end: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """One sequence's int32 (cu_seqlens_q, seqused_k): ``count`` queries ending at ``end``,
    built on the device (a host tensor would copy synchronously)."""
    cu = torch.arange(2, device=device, dtype=torch.int32) * count
    return cu, torch.full((1,), end, device=device, dtype=torch.int32)


def dense_positions(config: Qwen4Config) -> int:
    """Positions below this see all their complete groups, hence every earlier token."""
    return (config.index_budget // config.index_group + 1) * config.index_group - 1


@compile_rows
def project(config: Qwen4Config, w: IndexedAttention, x, cos, sin):
    """Normed, rotated queries (tokens, heads, d), the output gate (tokens, heads * d), keys
    and values (tokens, kv_heads, d), normed, rotated indexer queries (tokens, index_heads,
    index_dim) and raw indexer keys (tokens, index_dim)."""
    heads, kv, d = config.num_q_heads, config.num_kv_heads, config.head_dim
    index_heads, index_dim = config.index_heads, config.index_head_dim
    cos, sin = cos[:, None], sin[:, None]
    q, gate = torch.chunk(F.linear(x, w.q).unflatten(-1, (heads, 2 * d)), 2, dim=-1)
    q = rope(rms_norm(q, w.q_norm, config.rms_eps), cos, sin)
    k = rms_norm(F.linear(x, w.k).unflatten(-1, (kv, d)), w.k_norm, config.rms_eps)
    v = F.linear(x, w.v).unflatten(-1, (kv, d))
    index_q, index_k = torch.split(
        F.linear(x, w.index_qk), [index_heads * index_dim, index_dim], dim=-1
    )
    index_q = rms_norm(
        index_q.unflatten(-1, (index_heads, index_dim)), w.index_q_norm, config.rms_eps
    )
    return q, gate.flatten(1), rope(k, cos, sin), v, rope(index_q, cos, sin), index_k


@compile_rows
def gated_output(w: IndexedAttention, out, gate):
    return F.linear(out.flatten(1) * torch.sigmoid(gate), w.o)


def dense_attention(q: torch.Tensor, cache: Qwen4Cache, slot: int, start: int) -> torch.Tensor:
    """Causal GQA of the queries ``q`` (tokens, heads, d) at ``start ..`` over every cached key
    up to each, as contiguous (tokens, heads, d). Flash attention aligns a lower-right causal
    mask natively and needs no per-length plan; cuDNN costs ~50 ms to plan each new length."""
    count = q.shape[0]
    end = start + count
    keys, values = cache.k[slot, None, :, :end], cache.v[slot, None, :, :end]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            keys,
            values,
            attn_mask=causal_lower_right(count, end),
            enable_gqa=True,
        )
    return out[0].transpose(0, 1)


@torch.compile(dynamic=True, fullgraph=True, options=PREFILL_COMPILE_OPTIONS)
def visible_scores(dots: torch.Tensor, first: int, group: int) -> torch.Tensor:
    """HF's indexer scores up to the positive scale ``1 / sqrt(index_dim)``: fp32 (rows, groups)
    from the head dot products (rows, index_heads, groups) of positions ``first ..``, -inf at
    groups a row cannot see yet."""
    scores = dots.relu().sum(1)
    rows, groups = scores.shape
    complete = (first + 1 + torch.arange(rows, device=dots.device))[:, None] // group
    return scores.masked_fill(torch.arange(groups, device=dots.device) >= complete, float("-inf"))


def select_groups(config: Qwen4Config, cache: Qwen4Cache, slot: int, q: torch.Tensor, end: int):
    """HF's QSA selection for the indexer queries ``q`` (tokens, index_heads, index_dim) at
    positions ``end - tokens ..``, each of which sees more groups than the budget, from pooled
    groups already written: int32 (tokens, index_budget / index_group) ascending group ids."""
    count, heads = q.shape[:2]
    budget = config.index_budget // config.index_group
    pool = cache.index_groups[slot, : end // config.index_group]
    rows = max(1, SCORE_SLAB_BYTES // (4 * heads * pool.shape[0]))
    selected = []
    for first in range(0, count, rows):
        slab = q[first : first + rows]
        dots = torch.mm(slab.flatten(0, 1), pool.T, out_dtype=torch.float32)
        scores = visible_scores(
            dots.unflatten(0, (-1, heads)), end - count + first, config.index_group
        )
        selected.append(scores.topk(budget, dim=-1, sorted=False).indices.sort(dim=1).values.int())
    return torch.cat(selected)


def sparse_attention(config, cache: Qwen4Cache, slot: int, q, groups, end: int) -> torch.Tensor:
    """Attention of the queries ``q`` (tokens, heads, d) at positions ``end - tokens ..`` to the
    ``groups``' tokens and their own incomplete group."""
    page = page_size(cache.max_len)
    # (kv, max_len, d) -> (pages, page, kv, d) views of the position-indexed caches.
    keys, values = (c[slot].transpose(0, 1).unflatten(0, (-1, page)) for c in (cache.k, cache.v))
    return paged_sparse_decode(
        q,
        PagedKV(keys, values, page_table(end, page, q.device)),
        groups,
        *sequence(q.shape[0], end, q.device),
        index_block_size=config.index_group,
    )


def warm_spark_splits(config: Qwen4Config, cache: Qwen4Cache, end: int) -> None:
    """Warm Attention Gym's sparse split and merge variants on already populated KV."""
    available = end - dense_positions(config)
    if not config.attention_layers or available < 2:
        return
    # GB10, two KV heads and a 2048-token budget: these lengths cover 16-, 8-,
    # 4- and 2-way merge tiles and the unsplit kernel. The warm prompt covers one row.
    lengths = (2, 3, 5, 10, 18)
    rows = min(available, lengths[-1])
    q = cache.k.new_zeros(rows, config.num_q_heads, config.head_dim)
    groups = torch.arange(
        config.index_budget // config.index_group, device=q.device, dtype=torch.int32
    )
    groups = groups.repeat(rows, 1)
    for n in lengths:
        if n <= rows:
            sparse_attention(config, cache, 0, q[:n], groups[:n], end)


def indexed_attention(
    config: Qwen4Config,
    w: IndexedAttention,
    cache: Qwen4Cache,
    slot: int,
    x: torch.Tensor,
    positions: torch.Tensor,
    start: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *group_rope: torch.Tensor,
) -> torch.Tensor:
    """``ref.indexed_attention`` for the tokens ``x`` at host position ``start``
    (``positions`` is ``start + arange(tokens)``); writes the same caches and returns
    (tokens, hidden)."""
    if not isinstance(start, int):
        raise TypeError("batched prefill needs a host start position")
    count, group = x.shape[0], config.index_group
    end = start + count
    if end > cache.max_len:
        raise ValueError(f"positions up to {end} exceed max_len {cache.max_len}")
    q, gate, k, v, index_q, index_k = project(config, w, x, cos, sin)
    cache.k[slot, :, start:end] = k.transpose(0, 1)
    cache.v[slot, :, start:end] = v.transpose(0, 1)
    cache.index_k[slot, start:end] = index_k
    if start // group < end // group:
        pool_index_groups(
            config,
            w,
            cache,
            slot,
            torch.arange(start // group, end // group, device=x.device),
            group_rope,
        )

    dense = min(count, max(0, dense_positions(config) - start))
    parts = []
    if dense:
        parts.append(dense_attention(q[:dense], cache, slot, start))
    if dense < count:
        groups = select_groups(config, cache, slot, index_q[dense:], end)
        parts.append(sparse_attention(config, cache, slot, q[dense:], groups, end))
    out = parts[0] if len(parts) == 1 else torch.cat(parts)
    return gated_output(w, out, gate)
