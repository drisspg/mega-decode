"""Strided prefill attention against FP64 SDPA with an explicit zero-valued sink."""

import math

import pytest
import torch

from mega_decode.inkling import ref
from mega_decode.inkling.prefill_attn_kernel import compile_attention, prefill_attend

from .test_inkling_prefill_attention import _oracle


def magnitudes(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((x.abs().mean(), x.square().mean().sqrt(), x.abs().amax()))


@pytest.mark.parametrize("full", [False, True], ids=["sliding", "full"])
@pytest.mark.usefixtures("requires_sm100_or_sm121")
@torch.no_grad()
def test_prefill_matches_sdpa(full):
    gen = torch.Generator(device="cuda").manual_seed(0)
    dim = 128

    def check(heads, kv, extent, start, count, sink=None, offset=0):
        end = start + count
        first = 0 if full else max(0, start - extent + 1)
        # Poison unused capacity: zero probabilities don't neutralize NaN values.
        cache = torch.full(
            (2, kv, end + 7, dim + offset), torch.nan, device="cuda", dtype=torch.bfloat16
        )
        keys, values = cache[:, :, :end, offset:].normal_(generator=gen)
        q = keys.new_empty(count, heads, dim + offset).normal_(generator=gen).transpose(0, 1)
        q = q[..., offset:]
        rel = keys.new_empty(count, heads, extent).normal_(generator=gen).transpose(0, 1)
        sinks = keys.new_empty(count, heads, 1 + offset).normal_(4, 2, generator=gen)
        sinks = sinks.transpose(0, 1)[..., :: 1 + offset]
        if sink is not None:
            sinks.fill_(sink)
        expected = _oracle(q, keys, values, rel, sinks, full)
        args = q, keys[:, first:], values[:, first:], rel, sinks, full, None
        actual = prefill_attend(*args)
        assert actual.shape == q.shape and actual.dtype == q.dtype
        # Same fp32 reduction and bf16 output-rounding allowance as flex_attend.
        eps = (math.sqrt(dim) + math.sqrt(end)) * torch.finfo(torch.float32).eps
        error = magnitudes(actual.double() - expected)
        baseline = magnitudes(ref.attend(*args).double() - expected)
        budget = baseline + (eps + torch.finfo(q.dtype).eps) * magnitudes(expected)
        assert actual.isfinite().all() and (error <= budget).all(), (start, count, error, budget)

    extent = 47 if full else 31
    check(6, 2, extent, 0, 137)
    misses = compile_attention.cache_info().misses
    check(6, 2, extent, 137, 53)
    check(6, 2, extent, 190, 16, sink=20)
    check(6, 2, extent, 206, 1, sink=-20)
    check(1, 1, 1, 0, 1)
    check(4, 2, 9, 83, 67, offset=1)
    for start, count in [(0, 512), (0, 2048), (2048, 2048), (8192, 1388)]:
        check(24, 8, 1024, start, count)
    assert compile_attention.cache_info().misses == misses


def test_prefill_requires_host_start_and_head_dim_128():
    x = torch.empty(1, 1, 64)
    with pytest.raises(
        ValueError, match="prefill_attend requires a host start position for prefill"
    ):
        prefill_attend(x, x, x, x, x, True, torch.tensor([0]))
    with pytest.raises(ValueError, match="head_dim=128"):
        prefill_attend(x, x, x, x, x, True, None)
