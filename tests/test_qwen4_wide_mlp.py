"""A wide MLP block must route and inject each row as if verified in its own pair."""

from dataclasses import replace

import pytest
import torch

from mega_decode.qwen4 import geometry, ref
from mega_decode.qwen4.tma_mlp import DOWN, GU, BlockMlpHalf, TmaMlpKernel

from .qwen4_tiny import fp8_layer


@pytest.mark.parametrize("rows,k", [(4, 9), (6, 8), (8, 8), (8, 31)])
def test_block_can_schedule_disjoint_expert_sets(rows, k):
    op = TmaMlpKernel(rows, 2048, 256, 512, 256, k, 1e-6, 3, True)
    # A shared expert and one distinct expert for every pick, even beyond one warp.
    slots = set(range(1 + rows * k))
    for opcode in (GU, DOWN):
        assert {u for code, _, u in op.body_rows() if code == opcode} == slots
    for name in ("act", "terms"):
        assert op.body_workspace[name][1][:2] == (len(slots), rows)


def test_block_injection_needs_one_lane_for_the_shared_expert():
    with pytest.raises(ValueError, match="shared expert"):
        TmaMlpKernel(8, 2048, 256, 512, 256, 32, 1e-6, 3, True)


@pytest.mark.parametrize("rows,direct", [(6, False), (8, True)])
@torch.inference_mode()
def test_wide_fp8_union_replay_matches_pairs(requires_qwen4_gpu, monkeypatch, rows, direct):
    if direct:  # Exercise GB10's W8A16 path even on SM100.
        monkeypatch.setattr(geometry, "streams_fp8", lambda device: False)
    c = replace(
        ref.KERNEL_TEST_CONFIG,
        hidden_size=512,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        num_experts=256,
        layer_types=(ref.LINEAR,),
        ple_layers=(),
    )
    layer = fp8_layer(ref.random_weights(c, seed=21, device="cuda").layers[0])
    hc, w = layer.mlp_hc, layer.moe
    # Give each mixed input its own positive router coordinate, keeping dense inputs
    # for the shared scalar gate and expert projections. Include bit 31 of every tile.
    hc.up.zero_()
    hc.norm.zero_()
    gen = torch.Generator(device="cuda").manual_seed(17)
    original = torch.randn(rows, c.hc_size, device="cuda", generator=gen).bfloat16()
    row = torch.arange(rows, device="cuda")
    original.view(rows, c.hc_count, -1)[:, :, :rows] = torch.eye(rows, device="cuda")[:, None]
    selected = 32 * torch.arange(c.experts_per_token, device="cuda") + 31 - row[:, None]
    w.router.zero_()
    w.router[selected, row[:, None]] = 4

    wide, pair = (BlockMlpHalf(c, n, device="cuda", fp8=True) for n in (rows, 2))
    h = original.clone()
    out, expected = torch.empty_like(h), torch.empty_like(h)
    wide(hc, w, h, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wide(hc, w, h, out)
    # Grow and shrink the union across the 32-pick boundary in the same graph.
    for source in (row, row % 3, row.flip(0)):
        h.copy_(original[source])
        out.fill_(torch.nan)
        graph.replay()
        assert torch.equal(wide.expert_ids, selected[source])
        for start in range(0, rows, 2):
            block = slice(start, start + 2)
            pair(hc, w, h[block], expected[block])
            assert torch.equal(wide.buffers["weights"][block], pair.buffers["weights"])
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
