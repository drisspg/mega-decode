"""Alternate unrelated routed MLP layers on one fused TMA half without leaking ready rows."""

from dataclasses import replace

import pytest
import torch

from mega_decode.qwen4 import geometry, ref
from mega_decode.qwen4.tma_mlp import BlockMlpHalf

from .test_qwen4_block_mlp import error_budget, fp32_moe, mlp_layer

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False)])
@torch.inference_mode()
def test_replay_changes_union_and_layer(tokens, checked):
    torch.manual_seed(0)
    c, hc, w = mlp_layer(16)
    other = ref.random_weights(c, seed=21, device="cuda").layers[0]
    layers = [(hc, w), (other.mlp_hc, other.moe)]
    buf = [
        (
            torch.randn(tokens, c.hc_size, device="cuda").bfloat16(),
            torch.empty((tokens, c.hc_size), device="cuda", dtype=torch.bfloat16),
        )
        for _ in layers
    ]
    ids = [
        torch.empty((tokens, c.experts_per_token), device="cuda", dtype=torch.int32)
        for _ in layers
    ]
    stage = BlockMlpHalf(c, tokens, checked=checked, device="cuda")
    ((fn, op, *args),) = stage.kernels()
    fn(op, *args)
    assert op.checks().channels["w"].tma == "verified"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for (hc, w), (h, out), chosen in zip(layers, buf, ids):
            stage(hc, w, h, out)
            chosen.copy_(stage.expert_ids)
    for same in (False, True):
        for h, out in buf:
            h.normal_()
            if same:
                h[1:].copy_(h[:1].expand_as(h[1:]).clone())
            out.fill_(torch.nan)
        graph.replay()
        for (hc, w), (h, out), chosen in zip(layers, buf, ids):
            x, scale = ref.hyper_connection(c, hc, h)
            expect = ref.route(c, w, x)[1].sort(dim=-1).values
            assert torch.equal(chosen, expect)
            assert (chosen.unique().numel() == c.experts_per_token) == same
            y = ref.moe(c, w, x)
            high = fp32_moe(w, x, expect)
            error_budget(out, ref.inject(h, y, scale), ref.inject(h.float(), high, scale.float()))


@torch.inference_mode()
@pytest.mark.parametrize("tokens", [2, 3, 4])
def test_fp8_block_replay_matches_expanded_experts(tokens, monkeypatch):
    # SM100 has its own W8A8 coverage; exercise the direct GB10 W8A16 schedule here.
    monkeypatch.setattr(geometry, "streams_fp8", lambda device: False)
    torch.manual_seed(17)
    c, hc, w = mlp_layer(16)

    def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e, m, k = weight.shape
        shape = (e, m // ref.FP8_BLOCK, k // ref.FP8_BLOCK)
        scale = (torch.rand(shape, device="cuda") + 0.5) / 256
        return (weight * 256).to(torch.float8_e4m3fn), scale

    gu, gs = quantize(w.gate_up)
    down, ds = quantize(w.down)
    packed = replace(w, gate_up=gu, down=down, gate_up_scale=gs, down_scale=ds)
    expanded = replace(w, gate_up=ref.expert_matrix(gu, gs), down=ref.expert_matrix(down, ds))
    stage, oracle = (
        BlockMlpHalf(c, tokens, fp8=True, device="cuda"),
        BlockMlpHalf(c, tokens, device="cuda"),
    )
    h = torch.randn(tokens, c.hc_size, device="cuda").bfloat16()
    out, expected = torch.empty_like(h), torch.empty_like(h)
    stage(hc, packed, h, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, packed, h, out)
    for same in (True, False):
        h.normal_()
        if same:
            h[1:].copy_(h[:1].clone())
        oracle(hc, expanded, h, expected)
        graph.replay()
        assert (stage.expert_ids.unique().numel() == c.experts_per_token) == same
        # Scaling rounds to BF16 before following the same MMA and reduction tree.
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
