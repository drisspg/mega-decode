"""The SM100 verify block multiplies native E4M3 experts against per-token E4M3 inputs
(W8A8), with 128-column scales and changing unions in one graph."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from mega_decode.megakernel.launch import tagged_values
from mega_decode.qwen4 import fp8_experts, ref
from mega_decode.qwen4.tma_mlp import DOWN, GU, BlockMlpHalf

from .qwen4_tiny import fp32_copy, poison_unselected_experts, sparse_fp8_projection
from .test_qwen4_block_mlp import error_budget

pytestmark = pytest.mark.usefixtures("requires_sm100", "seed_torch", "fp32_bf16_matmul_reductions")


@pytest.mark.parametrize(
    "tokens,hidden,width,checked", [(2, 768, 256, True), (4, 2048, 512, False)]
)
@torch.inference_mode()
def test_fp8_expert_graph(tokens, hidden, width, checked):
    # H768 ends both dots with a half-full packed stage.
    c = replace(
        ref.KERNEL_TEST_CONFIG,
        hidden_size=hidden,
        moe_intermediate_size=width,
        shared_intermediate_size=width,
        num_experts=8,
        experts_per_token=4,
        layer_types=(ref.LINEAR,),
        ple_layers=(),
    )
    layer = ref.random_weights(c, seed=19, device="cuda").layers[0]
    hc, w = layer.mlp_hc, layer.moe
    gu, sg = sparse_fp8_projection(w.gate_up)
    down, sd = sparse_fp8_projection(w.down)
    w = replace(w, gate_up=gu, down=down, gate_up_scale=sg, down_scale=sd)
    hc.norm.zero_()
    hc.up.zero_()
    hc.inject.zero_()
    w.shared_down.zero_()
    # Integer multiples of 1/16 have exact sums of squares; every stream of a token
    # is the same. This isolates the expert path from alternate HC dot-product trees.
    row = torch.randint(-16, 17, (tokens, hidden), device="cuda").bfloat16() / 16
    row[:, :128] = 0  # zero activation scale, not just zero individual codes
    h = row.repeat(1, c.hc_count)
    out = torch.empty_like(h)
    stage = BlockMlpHalf(c, tokens, checked=checked, fp8=True, device="cuda")
    assert stage.op.get_name().endswith("_fp8a")
    # Inspect the final per-CTA instruction streams, not just the op's pre-deal row list.
    # Routed DOWN overwrites the mixed-input codes used by routed GU.
    ops, _, slots, _ = stage.table.view(-1, stage.ctas, 4).unbind(-1)
    after_down = ((ops == DOWN) & (slots > 0)).cumsum(0) != 0
    assert not ((ops == GU) & (slots > 0) & after_down).any()
    stage(hc, w, h, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, w, h, out)
    for same in (False, True):
        if same:
            h[1:].copy_(h[:1].expand_as(h[1:]).clone())
        out.fill_(torch.nan)
        graph.replay()
        x, scales = ref.hyper_connection(c, hc, h)
        ids = ref.route(c, w, x)[1].sort(-1).values
        assert torch.equal(stage.expert_ids, ids)
        assert (ids.unique().numel() == c.experts_per_token) == same
        expected = ref.inject(h, fp8_experts.moe(c, w, x), scales)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if checked:
        assert stage.op.checks().channels["w"].tma == "verified"


@torch.inference_mode()
def test_dense_fp8_block_matches_oracle():
    c = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=(), num_experts=256)
    layer = ref.random_weights(c, seed=19, device="cuda").layers[0]
    hc = layer.mlp_hc
    gen = torch.Generator(device="cuda").manual_seed(3)

    def pack(weight):
        e, m, k = weight.shape
        shape = (e, m // ref.FP8_BLOCK, k // ref.FP8_BLOCK)
        scale = (torch.rand(shape, device="cuda", generator=gen) + 0.5) / 256
        return (weight * 256).to(torch.float8_e4m3fn), scale

    gu, gs = pack(layer.moe.gate_up)
    down, ds = pack(layer.moe.down)
    w = replace(layer.moe, gate_up=gu, gate_up_scale=gs, down=down, down_scale=ds)
    h = torch.randn(3, c.hc_size, device="cuda").bfloat16()
    x, scales = ref.hyper_connection(c, hc, h)
    # Keep a clear top-k margin for each token, including experts in the last router tile.
    ids = (11 * torch.arange(3 * c.experts_per_token, device=h.device)).view(3, -1)
    w.router[ids] += x[:, None]
    stage = BlockMlpHalf(c, 3, fp8=True, device="cuda")
    out = torch.empty_like(h)
    stage(hc, w, h, out)
    assert torch.equal(stage.expert_ids, ids)

    # Check the dense routed dots before route weighting, shared addition and HC injection
    # can mask errors. Condition each projection on its actual BF16 input to isolate its error.
    mixed = stage.buffers["mixed"]
    act = tagged_values(stage.buffers["act"]).bfloat16()
    terms = tagged_values(stage.buffers["terms"])
    block = ref.FP8_BLOCK
    for t, (experts, slots) in enumerate(zip(ids.tolist(), stage.buffers["slots"].tolist())):
        for e, u in zip(experts, slots):
            gate, up = fp8_experts.linear(
                mixed[t : t + 1], w.gate_up[e], w.gate_up_scale[e]
            ).chunk(2, -1)
            # Empirical FP32-reduction + BF16 SwiGLU budget, not an exact ULP count.
            torch.testing.assert_close(act[u, t], (F.silu(gate) * up)[0], rtol=2**-6, atol=1e-4)
            codes, sx = fp8_experts.quantize_rows(act[u, t])
            a = (codes.double() * sx.double()[:, None]).flatten()
            sw = w.down_scale[e].repeat_interleave(block, 0).repeat_interleave(block, 1)
            matrix = w.down[e].double() * sw
            high = matrix @ a
            # Different FP32 dot trees are valid. Bound their roundoff from the operands
            # (including cancellation) and allow one final nearest-BF16 rounding.
            n = block + a.numel() // block + 2
            roundoff = (2 * n * torch.finfo(torch.float32).eps) * (matrix.abs() @ a.abs())
            budget = (high.bfloat16().double() - high).abs() + roundoff
            excess = (terms[u, t] - high).abs() - budget
            assert (excess <= 0).all(), (t, e, excess.max().item())

    # Exercise nonzero shared and HC terms against eager at both precisions. FP8 codes
    # and their FP32 scales need no copy: the oracle promotes only the selected experts.
    high_w = replace(w, **{k: v.float() for k, v in vars(w).items() if v.dtype == torch.bfloat16})
    high_x, high_scales = ref.hyper_connection(c, fp32_copy(hc), h.float())
    error_budget(
        out,
        ref.inject(h, fp8_experts.moe(c, w, x), scales),
        ref.inject(h.float(), fp8_experts.moe(c, high_w, high_x), high_scales),
    )
    expected = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, w, h, out)
    poison_unselected_experts(w, ids)
    out.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
