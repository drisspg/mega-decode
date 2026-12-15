"""Batched prefill indexed attention against the eager oracle at host positions."""

import math

import pytest
import torch

from mega_decode.qwen4 import prefill_attention as prefill
from mega_decode.qwen4 import ref
from mega_decode.qwen4.ref import INDEXED, IndexedAttention, Qwen4Cache, Qwen4Config

from .qwen4_tiny import compare_logits, fp32_copy

pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu", "fp32_bf16_matmul_reductions")

# Two complete groups per query: rows at positions < 11 attend densely.
TINY = Qwen4Config(
    hidden_size=256, layer_types=(INDEXED,), num_q_heads=4, num_kv_heads=2, head_dim=64,
    rotary_dim=16, index_heads=2, index_head_dim=32, index_budget=8,
)  # fmt: skip
REAL = Qwen4Config(layer_types=(INDEXED,))


def attention_weights(config: Qwen4Config, seed: int) -> IndexedAttention:
    generator = torch.Generator("cuda").manual_seed(seed)

    def matrix(rows, cols):
        return (torch.randn(rows, cols, device="cuda", generator=generator) / cols**0.5).bfloat16()

    def vector(n):
        return (0.1 * torch.randn(n, device="cuda", generator=generator)).bfloat16()

    h, heads, kv, d = config.hidden_size, config.num_q_heads, config.num_kv_heads, config.head_dim
    index = config.index_head_dim
    return IndexedAttention(
        q=matrix(2 * heads * d, h), k=matrix(kv * d, h), v=matrix(kv * d, h),
        o=matrix(h, heads * d), q_norm=vector(d), k_norm=vector(d),
        index_qk=matrix((config.index_heads + 1) * index, h),
        index_q_norm=vector(index), index_k_norm=vector(index),
    )  # fmt: skip


def run_chunks(fn, config, w, cache, chunks, seed, *, start=0, dtype=torch.bfloat16):
    """Feed the same random activations (rounded to bf16, then cast to ``dtype``) chunk by
    chunk at host positions; returns the outputs."""
    generator = torch.Generator("cuda").manual_seed(seed)
    outs = []
    for count in chunks:
        x = torch.randn(count, config.hidden_size, device="cuda", generator=generator).bfloat16()
        positions = torch.arange(start, start + count, device="cuda")
        cos, sin = (t.to(dtype) for t in ref.rope_cos_sin(config, positions))
        outs.append(fn(config, w, cache, 0, x.to(dtype), positions, start, cos, sin))
        start += count
    return outs


def selection_mask(config, groups, start, end) -> torch.Tensor:
    """(tokens, keys) mask of the selected groups' tokens and each row's incomplete group; rows
    before ``end - len(groups)`` attend densely."""
    group, keys = config.index_group, torch.arange(end, device="cuda")
    positions = torch.arange(start, end, device="cuda")[:, None]
    mask = keys <= positions
    if len(groups):
        scored = slice(end - start - len(groups), None)
        visible = torch.zeros(len(groups), math.ceil(end / group), dtype=torch.bool, device="cuda")
        visible.scatter_(1, groups.long().clamp(min=0), groups >= 0)
        tail = keys >= (positions[scored] + 1) // group * group
        mask[scored] &= visible[:, keys // group] | tail
    return mask


@pytest.mark.parametrize(
    ("config", "max_len", "chunks"),
    [
        (TINY, 64, [5]),  # shorter than one chunk, all dense
        (TINY, 64, [3, 6, 1, 13, 22]),  # unaligned resumes, dense/sparse split mid-chunk
        (TINY, 68, [30, 38]),  # ends at a capacity of 4-position pages
        (REAL, 8192, [1500, 1000, 1700]),  # true widths: dense, split, scored (>512 groups)
    ],
    ids=["short", "unaligned-resume", "end-at-capacity", "real-width"],
)
def test_matches_oracle_given_its_selection(config, max_len, chunks, monkeypatch):
    """Caches equal the oracle's and outputs match it within bf16 error when it attends to
    the same tokens. HF breaks equal-score ties arbitrarily (test_selection_is_ranked_and_causal
    checks the selection itself), so the oracle replays the selection."""
    w, cache = attention_weights(config, 7), Qwen4Cache.empty(config, max_len, device="cuda")
    selections = {}  # chunk end -> scored rows' groups
    select = prefill.select_groups

    def record(config, cache, slot, q, end):
        selections[end] = select(config, cache, slot, q, end)
        return selections[end]

    monkeypatch.setattr(prefill, "select_groups", record)
    outs = run_chunks(prefill.indexed_attention, config, w, cache, chunks, seed=3)
    indexer = ref.indexer

    def replayed(config, w, cache, slot, x, positions, start, cos, sin):
        indexer(config, w, cache, slot, x, positions, start, cos, sin)  # writes the index caches
        end = start + len(x)
        groups = selections.get(end, torch.empty(0, 1, dtype=torch.int32, device="cuda"))
        return selection_mask(config, groups, start, end)

    monkeypatch.setattr(ref, "indexer", replayed)
    oracle_cache = Qwen4Cache.empty(config, max_len, device="cuda")
    low = run_chunks(ref.indexed_attention, config, w, oracle_cache, chunks, seed=3)
    for name in ("k", "v", "index_k", "index_groups"):
        torch.testing.assert_close(getattr(cache, name), getattr(oracle_cache, name))
    high_cache, high_w = fp32_copy(Qwen4Cache.empty(config, max_len, device="cuda")), fp32_copy(w)
    high = run_chunks(
        ref.indexed_attention, config, high_w, high_cache, chunks, seed=3, dtype=torch.float32
    )
    for i, (out, bf16, fp32) in enumerate(zip(outs, low, high, strict=True)):
        metrics = compare_logits(out.flatten(), bf16.flatten(), fp32.flatten())
        assert metrics["passed"], (i, metrics)


@pytest.mark.parametrize(
    ("config", "prefix", "count", "slab_rows"),
    [
        (TINY, 9, 40, None),
        (TINY, 9, 40, 10),  # 38 scored rows: three slabs and a partial tail
        (REAL, 2047, 2100, None),
        (REAL, 2047, 2100, 600),  # 2096 scored rows: three slabs and a partial tail
    ],
    ids=["tiny", "tiny-slabs", "real-width", "real-width-slabs"],
)
def test_selection_is_ranked_causal_and_repeatable(config, prefix, count, slab_rows, monkeypatch):
    """Each scored row keeps a top-scoring set of the budget's size among its complete groups,
    sorted, and the same set on every call, even with scores tied at the cutoff (a group whose
    ReLU'd dots all vanish scores 0, common just past the budget). Rows of later score slabs
    see the groups complete at their own positions."""
    if slab_rows is not None:
        groups = (prefix + count) // config.index_group
        monkeypatch.setattr(
            prefill, "SCORE_SLAB_BYTES", slab_rows * 4 * config.index_heads * groups
        )
    w = attention_weights(config, 11)
    cache = Qwen4Cache.empty(config, 8192 if config is REAL else 64, device="cuda")
    run_chunks(prefill.indexed_attention, config, w, cache, [prefix], seed=12)
    generator = torch.Generator("cuda").manual_seed(13)
    x = torch.randn(count, config.hidden_size, device="cuda", generator=generator).bfloat16()
    end = prefix + count
    cos, sin = ref.rope_cos_sin(config, torch.arange(prefix, end, device="cuda"))
    ref.indexer(config, w, cache, 0, x, torch.arange(prefix, end, device="cuda"), prefix, cos, sin)
    dense = prefill.dense_positions(config) - prefix
    index_q = prefill.project(config, w, x, cos, sin)[4][dense:]
    groups = prefill.select_groups(config, cache, 0, index_q, end)
    for _ in range(3):
        torch.testing.assert_close(
            prefill.select_groups(config, cache, 0, index_q, end), groups, atol=0, rtol=0
        )
    budget = config.index_budget // config.index_group
    assert groups.shape == (count - dense, budget) and (groups.diff(dim=-1) > 0).all()

    index_q = index_q.float()
    scores = (index_q @ cache.index_groups[0].float().T).relu().sum(1)
    complete = (
        torch.arange(prefix + dense + 1, end + 1, device="cuda")[:, None] // config.index_group
    )
    ids = torch.arange(scores.shape[1], device="cuda")
    assert (groups < complete).all()
    chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, groups.long(), True)
    rejected = (ids < complete) & ~chosen
    cutoff = scores.gather(1, groups.long()).min(1, keepdim=True).values
    best_rejected = scores.masked_fill(~rejected, -1).amax(1, keepdim=True)
    torch.testing.assert_close(torch.maximum(cutoff, best_rejected), cutoff)
    assert (rejected & (scores == cutoff)).any(), "no tie at the cutoff exercised"


def test_ignores_unwritten_cache_rows_and_repeats_bitwise():
    """Each chunk reads only rows already written (rows at or after its end, including the
    open pool group, never reach the output), and a repeated call sums in the same order."""
    config, max_len, chunks = REAL, 8192, [2001, 2600]
    w = attention_weights(config, 5)
    outs = []
    for poison in (False, True, True):
        cache = Qwen4Cache.empty(config, max_len, device="cuda")
        if poison:
            for tensor in (cache.k, cache.v, cache.index_k, cache.index_groups):
                tensor.fill_(float("nan"))
        outs.append(run_chunks(prefill.indexed_attention, config, w, cache, chunks, seed=9))
    for clean, *poisoned in zip(*outs, strict=True):
        assert torch.isfinite(clean).all()
        for out in poisoned:
            torch.testing.assert_close(out, clean, atol=0, rtol=0)


def test_new_lengths_reuse_compiled_kernels(triton_compiles):
    """After lengths covering each regime, other lengths and starts compile nothing new."""
    w = attention_weights(TINY, 1)

    def prompts(*schedules):
        for chunks in schedules:
            cache = Qwen4Cache.empty(TINY, 256, device="cuda")
            run_chunks(prefill.indexed_attention, TINY, w, cache, chunks, seed=2)
        return torch._dynamo.utils.counters["stats"]["unique_graphs"], sum(
            triton_compiles.values()
        )

    warm = prompts([1, 1, 2], [5, 16, 3], [17, 32, 48, 7], [33, 64, 159])
    assert prompts([2, 1, 1], [7, 9, 18], [21, 50, 64, 3], [100, 40, 116]) == warm
