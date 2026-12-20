"""Compare grouped projections with single-width launches on the device under test."""

from dataclasses import replace

import pytest
import torch

from mega_decode.glimmer import packing, prefill, prefill_gemm, ref

from .test_glimmer_layer import _graph_names
from .test_glimmer_prefill_graph import _models


@pytest.fixture(params=["plain", "packed", "nvfp4"])
def target(request, seed_torch):
    weights, _ = _models(request.param == "nvfp4")
    layer = weights.layers[0]
    fields = ref._projections(weights.config).values()
    if request.param == "packed":
        layer = replace(
            layer,
            **{name: packing.pack_projection(getattr(layer, name)) for name, _, _ in fields},
        )
    elif request.param == "nvfp4":
        # A single postscale shared across the group would produce wrong results.
        for i, (name, _, _) in enumerate(fields):
            getattr(layer, name).weight_scale_2.fill_(0.011 + i * 0.003)
    return replace(weights, layers=(layer, layer))


def check_replay(binding, x, run, expected):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    run()
    with torch.cuda.graph(graph):
        outputs = run()
    graph.instantiate()
    capacity = len(x)
    for live in (capacity, 0, 1, 15, 16, 17, 64, 169, 255, 256, 257, 512, 1024, 2047):
        binding.begin(capacity - live, live)
        for out in outputs:
            out.fill_(torch.nan)
        for _ in range(3):
            graph.replay()
        for out, want in zip(outputs, expected, strict=True):
            assert torch.equal(out[:live].view(torch.int16), want[:live].view(torch.int16))
            assert out[live:].isnan().all()

    row = x[0].clone()
    x.fill_(torch.nan)
    for live in (1, 17, 257, capacity):
        x[live - 1].copy_(row)
        binding.begin(3072, live)
        graph.replay()
        for out, want in zip(outputs, expected, strict=True):
            assert torch.equal(out[live - 1].view(torch.int16), want[0].view(torch.int16))
        x[live - 1].fill_(torch.nan)
    return graph


def test_attention_fanout(target):
    binding = prefill.bind(target, None)
    layer = target.layers[0]
    x = target.norm.new_empty(prefill.CAPACITY, target.config.hidden_size).normal_()
    singles = binding.begin(0, len(x)).linear
    expected = ref.attention_inputs(x, layer, linear=singles)

    def run():
        return binding.bound.attention_inputs(x, layer)

    # At N=8,704 the K/V MMA strip grows from 64 to 256 rows. Bitwise
    # equality across widths is observed on GB300, not guaranteed by the MMA.
    graph = check_replay(binding, x, run, expected)
    (launch,) = _graph_names(graph)
    assert "_fanout_" in launch

    # Each CTA in strip zero writes a private clipped descriptor. Local K/V
    # tile numbers repeat; using those as keys would alias two writers.
    slots = binding.projections.slots
    slots.zero_()
    binding.begin(0, 1)
    graph.replay()
    tiles = sum(t.shape[1] for t in expected) // prefill_gemm.M
    assert slots.any(dim=1).sum().item() == tiles


def test_unbindable_attention_weight_only_splits_its_layer(seed_torch, monkeypatch):
    weights, _ = _models(False)
    first, other = weights.layers
    other = replace(other, v=other.v.T.contiguous().T)
    logs = []
    monkeypatch.setattr(prefill, "_report_projections", logs.append)
    binding = prefill.bind(replace(weights, layers=(first, other)), None)
    assert "attention fan-out 1/2 layers" in logs[0]
    ops = binding.begin(0, 17)
    x = weights.norm.new_empty(17, weights.config.hidden_size).normal_()
    for layer in (first, other):
        actual = ops.attention_inputs(x, layer)
        expected = ref.attention_inputs(x, layer, linear=ops.linear)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_native_fanout_is_not_a_valid_group():
    with pytest.raises(ValueError, match="fan-out"):
        prefill_gemm.NativeGemm((256, 256), 6656)
