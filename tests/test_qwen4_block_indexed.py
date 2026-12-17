"""Qwen4 T-row indexed verification: causal group boundaries, sparse selection and rewind."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_indexed import BlockIndexedHalf

from .qwen4_tiny import compare_logits

pytestmark = pytest.mark.usefixtures(
    "requires_sm100", "seed_torch", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.fixture(scope="module")
def layer(requires_sm100):
    config = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=(), num_experts=8
    )
    return config, ref.random_weights(config, seed=45, device="cuda").layers[0]


def as_float(weights):
    return replace(weights, **{f.name: getattr(weights, f.name).float() for f in fields(weights)})


def oracle(config, hc, w, h, pos, initial, dtype):
    k, v, raw, pool = (a.to(dtype, copy=True) for a in initial)
    cache = SimpleNamespace(
        k=k[None], v=v[None], index_k=raw[None], index_groups=pool[None], max_len=k.size(1)
    )
    positions = torch.arange(pos, pos + len(h), device=h.device)
    cos, sin = ref.rope_cos_sin(config, positions)
    x, scale = ref.hyper_connection(config, hc, h)
    block = ref.indexed_attention(config, w, cache, 0, x, positions, pos, cos, sin)
    return ref.inject(h, block, scale)


@pytest.mark.parametrize("tokens,checked", [(2, True), (4, False)])
@torch.no_grad()
def test_dense_block_is_causal_and_matches_t_token_oracle(layer, tokens, checked):
    c, layer = layer
    w, hc = layer.mixer, layer.attn_hc
    h = hc.norm.new_empty((tokens, c.hc_size))
    pos = torch.zeros(1, dtype=torch.int32, device=h.device)
    capacity = 16
    half = BlockIndexedHalf(c, tokens, max_len=capacity, checked=checked, device="cuda")
    caches = [
        h.new_empty(shape)
        for shape in (
            (2, capacity, 256),
            (2, capacity, 256),
            (capacity, 128),
            (capacity // 4, 128),
        )
    ]
    actual = torch.empty_like(h)
    [(compile_fn, *args)] = half.kernels()
    compile_fn(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        half(hc, w, *caches, h, pos, actual)
    for start in (0, 3, capacity - tokens, 2):
        pos.fill_(start)
        h.normal_()
        k, v, raw, pool = [t.normal_() for t in caches]
        k[:, start:] = v[:, start:] = torch.nan
        raw[start:] = pool[start // 4 :] = torch.nan
        # The eager dense reference multiplies even masked rows. Set them to finite zero in
        # its copy only; the kernel must not consume them. Prefix caches are identical.
        finite = [a.nan_to_num() for a in caches]
        expected = oracle(c, hc, w, h, start, finite, h.dtype)
        high = oracle(c, as_float(hc), as_float(w), h.float(), start, finite, torch.float32)
        graph.replay()
        complete = (start + tokens) // 4
        assert torch.isfinite(pool[:complete]).all()
        for result, low, fp32 in zip(actual, expected, high):
            report = compare_logits(result, low, fp32)
            assert report["passed"], (start, report)
        kept = actual.clone()
        actual.fill_(torch.nan)
        graph.replay()
        assert torch.equal(actual, kept)
        # The final speculative row's projected K/V (or newly pooled key) can't leak to
        # earlier rows, even with an adversarial future row or a rewind into its group.
        h[-1].normal_()
        graph.replay()
        assert torch.equal(actual[:-1], kept[:-1])


@pytest.mark.parametrize("tokens,start", [(2, 2050), (4, 8193)])
@torch.no_grad()
def test_sparse_selection_and_pv_never_load_rejected_or_future_values(layer, tokens, start):
    c, layer = layer
    hc, w = layer.attn_hc, layer.mixer
    end = start + tokens
    capacity = (end + 7) // 4 * 4
    pos = torch.tensor([start], dtype=torch.int32, device="cuda")
    h = hc.norm.new_empty((tokens, c.hc_size)).normal_()
    half = BlockIndexedHalf(c, tokens, max_len=capacity, checked=tokens == 2, device="cuda")
    # Historical groups tie at zero. Unlike PyTorch's unspecified topk tie order the kernel
    # orders ties by ascending physical group ID. A newly completed group can outscore them.
    k, v = (h.new_empty((2, capacity, 256)).normal_() for _ in range(2))
    raw = h.new_empty((capacity, 128)).normal_()
    pool = h.new_zeros((capacity // 4, 128))
    k[:, start:] = v[:, start:] = raw[start:] = pool[start // 4 :] = torch.nan
    output = torch.empty_like(h)
    half(hc, w, k, v, raw, pool, h, pos, output)
    # Verify group sets and the BF16 attention result with a physical gather over each
    # oracle-selected list (independent of kernel QK, softmax, PV and output GEMV).
    selected_union = torch.zeros(start, device=h.device, dtype=torch.bool)
    originals = output.clone()
    _, scale = ref.hyper_connection(c, hc, h)
    _, fp_scale = ref.hyper_connection(c, as_float(hc), h.float())
    for t in range(tokens):
        length = start + t + 1
        complete = length // 4
        scores = (half.iq[t].float() @ pool[:complete].float().T).relu().sum(0)
        groups = scores.argsort(descending=True, stable=True)[:512].sort().values
        torch.testing.assert_close(half.groups[t, : len(groups)].long(), groups, rtol=0, atol=0)
        rows = torch.cat(
            [
                (groups[:, None] * 4 + torch.arange(4, device=h.device)).flatten(),
                torch.arange(complete * 4, length, device=h.device),
            ]
        )
        selected_union[rows[rows < start]] = True
        q = half.q[t][None, :, None]
        gate = half.gate[t : t + 1]
        keys, values = k.index_select(1, rows), v.index_select(1, rows)
        mask = torch.ones(1, rows.numel(), device=h.device, dtype=torch.bool)
        low = ref.selected_attention(q, gate, keys, values, mask, w.o, grouped=False)[0]
        high = ref.selected_attention(
            q.float(), gate.float(), keys.float(), values.float(), mask, w.o.float(), grouped=False
        )[0]
        # Check the public result rather than assuming a temporary for the O projection:
        # the final projection can inject directly into the residual in registers.
        report = compare_logits(
            output[t], ref.inject(h[t], low, scale[t]), ref.inject(h[t].float(), high, fp_scale[t])
        )
        assert report["passed"], (length, report)
    # Poison old groups excluded by *every* query; repropose the same block identically.
    k[:, :start][:, ~selected_union] = v[:, :start][:, ~selected_union] = torch.nan
    half(hc, w, k, v, raw, pool, h, pos, output)
    assert torch.isfinite(output).all()
    assert torch.equal(originals, output)
