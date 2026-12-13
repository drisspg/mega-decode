"""Alternate unrelated routed MLP layers on one fused TMA half without leaking ready rows."""

import pytest
import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_mlp import BlockMlpHalf

from .test_qwen4_block_mlp import error_budget, fp32_moe, mlp_layer

pytestmark = pytest.mark.usefixtures(
    "requires_sm100", "seed_torch", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False)])
@torch.inference_mode()
def test_replay_changes_union_and_layer(tokens, checked):
    c, hc, w = mlp_layer(16)
    other = ref.random_weights(c, seed=21).layers[0]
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
    stage = BlockMlpHalf(c, tokens, checked=checked)
    ((fn, op),) = stage.kernels()
    fn(op)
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
