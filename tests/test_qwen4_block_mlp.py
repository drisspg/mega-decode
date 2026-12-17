"""Multi-token MoE uses only the block's union and preserves per-token BF16 expert order."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_mlp import BlockMlpHalf


def mlp_layer(experts):
    config = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=(), num_experts=experts
    )
    layer = ref.random_weights(config, seed=17, device="cuda").layers[0]
    return config, layer.mlp_hc, layer.moe


def fp32_moe(w, x, ids):
    """Independent FP32 oracle on the BF16 inputs; promote only experts actually selected."""
    x = x.float()
    scores = F.linear(x, w.router.float()).softmax(-1).gather(1, ids)
    weights = scores / scores.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for t, slot_ids in enumerate(ids.tolist()):
        for s, e in enumerate(slot_ids):
            gate, up = F.linear(x[t], w.gate_up[e].float()).chunk(2)
            out[t] += weights[t, s] * F.linear(F.silu(gate) * up, w.down[e].float())
    shared = F.silu(F.linear(x, w.shared_gate.float())) * F.linear(x, w.shared_up.float())
    return out + F.linear(x, w.shared_expert_gate.float()).sigmoid() * F.linear(
        shared, w.shared_down.float()
    )


def error_budget(actual, eager, high):
    # Compare worst and RMS error *per token*; HF and this launch have different dot trees.
    for measure in (lambda d: d.abs().amax(-1), lambda d: d.square().mean(-1).sqrt()):
        observed = measure(actual.float() - high)
        baseline = measure(eager.float() - high)
        floor = torch.finfo(torch.float32).eps * high.abs().amax(-1).clamp_min(1)
        assert (observed <= 2 * baseline + floor).all(), (observed, baseline)


@pytest.mark.parametrize("tokens,experts,checked", [(2, 16, True), (4, 256, False)])
@torch.no_grad()
def test_block_routes_overlap_and_replay(requires_sm100, tokens, experts, checked):
    c, hc, w = mlp_layer(experts)
    # Distinct orthogonal rows; the mixer gives x = 0.5 * each row, inject scales = 1.
    # Construct separated top-k cutoffs and overlap the tokens' expert sets by 4 slots.
    hc.norm.zero_()
    hc.up.zero_()
    hc.inject.zero_()
    col = torch.arange(c.hidden_size, device="cuda")
    rows = torch.stack([1 - 2 * (((col & t) % 2 + ((col & t) >> 1)) % 2) for t in range(tokens)])
    h = rows.bfloat16().repeat(1, c.hc_count)
    x, inject = ref.hyper_connection(c, hc, h)
    ids = (
        torch.arange(8, device="cuda") + torch.arange(tokens, device="cuda")[:, None] * 4 - 3
    ) % experts
    scores = torch.zeros(tokens, experts, device="cuda")
    scores.scatter_(1, ids, torch.linspace(1, 2, 8, device="cuda").expand_as(ids))
    w.router.copy_(scores.T @ x.float() / x[0].float().square().sum())
    unused = torch.ones(experts, dtype=torch.bool, device="cuda")
    unused[ids] = False
    w.gate_up.masked_fill_(unused[:, None, None], torch.nan)
    w.down.masked_fill_(unused[:, None, None], torch.nan)

    stage = BlockMlpHalf(c, tokens, checked=checked, device="cuda")
    out = torch.empty_like(h)
    stage(hc, w, h, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, w, h, out)
    for same in (False, True):
        if same:
            # The same graph must pick a smaller union this time; stale routing metadata from
            # the prior call would give visible, nonfinite or incorrect results.
            h[1:].copy_(h[:1].expand_as(h[1:]).clone())
        graph.replay()
        x, inject = ref.hyper_connection(c, hc, h)
        chosen = ref.route(c, w, x)[1].sort(dim=-1).values
        assert torch.equal(stage.expert_ids, chosen)
        assert chosen.unique().numel() == (8 if same else 8 + 4 * (tokens - 1))
        high = fp32_moe(w, x, chosen)
        eager = ref.moe(c, w, x)
        error_budget(
            out, ref.inject(h, eager, inject), ref.inject(h.float(), high, inject.float())
        )
        previous = out.clone()
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(previous, out)
    if checked:
        ((_, op, *_),) = stage.kernels()
        assert op.checks().liveness not in ("error", "possible deadlock"), op.describe()


@torch.no_grad()
def test_block_expert_sum_rounds_in_ascending_id_order(requires_sm100):
    c, hc, w = mlp_layer(16)
    h = torch.ones(2, c.hc_size, device="cuda", dtype=torch.bfloat16)
    hc.norm.fill_(1)
    hc.up.zero_()
    hc.inject.zero_()
    # The mixer supplies exactly 1 to every expert. The selected slots have nearly tied
    # probabilities, all 1/8 after rounding. Adding in probability order or in FP32 gives
    # four instead of zero, which changes every residual element.
    w.router.zero_()
    w.router[:, 0] = -1
    w.router[:8, 0] = w.router.new_tensor([7, 1, 2, 6, 5, 4, 3, 0]) / 4096
    w.gate_up[:8].zero_()
    w.gate_up[:8, 0, 0] = 16
    w.gate_up[:8, c.moe_intermediate_size, 0] = 1
    w.down[:8].zero_()
    w.down[:8, :, 0] = w.down.new_tensor([512, 1, 1, -512, 0, 0, 0, 0])[:, None]
    w.shared_down.zero_()
    stage = BlockMlpHalf(c, 2, device="cuda")
    out = torch.empty_like(h)
    stage(hc, w, h, out)
    assert torch.equal(out, h)
