"""Inkling prefill on unequal Q/KV lengths and strided views of the per-visit cache."""

import math

import pytest
import torch
import torch.nn.functional as F

from mega_decode.inkling import ref
from mega_decode.inkling.prefill_attention import flex_attend

from .inkling_tiny import requires_sm100_or_sm121  # noqa: F401


def _oracle(q, keys, values, rel_logits, sinks, full):
    """FP64 SDPA over the entire prefix, with the sink as an extra zero K/V pair."""
    heads, count, _ = q.shape
    length = keys.shape[1]
    bias = q.new_zeros((heads, count, length), dtype=torch.float64)
    for i, end in enumerate(range(length - count + 1, length + 1)):
        width = min(end, rel_logits.shape[-1])
        bias[:, i, end - width : end] = rel_logits[:, i, :width].flip(-1)
        bias[:, i, end:] = -torch.inf
        if not full:
            bias[:, i, : end - width] = -torch.inf
    return F.scaled_dot_product_attention(
        q[None].double(),
        F.pad(keys[None].double(), (0, 0, 0, 1)),
        F.pad(values[None].double(), (0, 0, 0, 1)),
        attn_mask=torch.cat((bias, sinks), dim=-1)[None],
        enable_gqa=True,
    )[0]


@pytest.mark.parametrize("full", [False, True], ids=["sliding", "full"])
@torch.no_grad()
@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_prefill_matches_sdpa_with_sink(full):
    config = ref.InklingConfig(
        num_q_heads=6, num_kv_heads=2, rel_extent=47, sliding_window=31, num_layers=2, num_passes=1
    )
    cache = ref.InklingCache.empty(config, max_len=211)
    gen = torch.Generator(device=cache.k.device).manual_seed(0)
    cache.k.normal_(generator=gen)
    cache.v.normal_(generator=gen)
    heads, dim = config.num_q_heads, config.head_dim
    extent = config.rel_extent if full else config.sliding_window

    def check_chunk(visit: int, start: int, count: int) -> None:
        end = start + count
        keys, values = cache.k[visit, :, :end], cache.v[visit, :, :end]
        first = 0 if full else max(0, start - extent + 1)
        q = keys.new_empty(count, heads, dim).normal_(generator=gen).transpose(0, 1)
        rel = keys.new_empty(count, heads, extent).normal_(generator=gen).transpose(0, 1)
        sinks = keys.new_empty(count, heads, 1).normal_(4, 2, generator=gen).transpose(0, 1)
        expected = _oracle(q, keys, values, rel, sinks, full)
        args = q, keys[:, first:], values[:, first:], rel, sinks, full, None
        actual = flex_attend(*args)
        assert actual.dtype == q.dtype

        def magnitudes(x):
            return torch.stack((x.abs().mean(), x.square().mean().sqrt(), x.abs().amax()))

        # The two fp32 reductions accumulate roundoff; the output rounds once to bf16.
        eps = (math.sqrt(dim) + math.sqrt(end)) * torch.finfo(torch.float32).eps
        error = magnitudes(actual.double() - expected)
        baseline = magnitudes(ref.attend(*args).double() - expected)
        budget = baseline + (eps + torch.finfo(q.dtype).eps) * magnitudes(expected)
        assert actual.isfinite().all() and (error <= budget).all(), (error, budget)

    check_chunk(0, 0, 137)
    check_chunk(0, 137, 53)
    # A new visit and new Q/KV lengths must reuse the prefixed-chunk graph.
    with torch.compiler.set_stance("fail_on_recompile"):
        check_chunk(1, 190, 16)
    check_chunk(1, 206, 1)
