"""SM100 streams FP8 experts through the weight ring as W8A8: per-token, per-128
E4M3 activation codes with unfloored FP32 scales, BF16 weighted terms summed in FP32 before
the shared expert (``fp8_experts`` oracle). test_qwen4_mlp_half still checks GB10's direct
W8A16 op on this device."""

from dataclasses import replace

import cutlass
import pytest
import torch
import torch.nn.functional as F
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.megakernel.launch import table_of
from mega_decode.qwen4 import common, fp8_experts, gdn_half, indexed_half, ref
from mega_decode.qwen4.block_fp8 import BLOCK_K, fp8_block
from mega_decode.qwen4.mixer_kernel import Mixer
from mega_decode.qwen4.mlp_half import DOWN, GATEUP, MlpHalf
from mega_decode.qwen4.runner import Qwen4Megakernel
from mega_decode.qwen4.visit_kernel import Visit

from .qwen4_tiny import (
    compare_logits,
    fp8_layer,
    fp32_copy,
    poison_unselected_experts,
    sparse_fp8_projection,
)

pytestmark = pytest.mark.usefixtures("requires_sm100", "seed_torch")
THREADS = 128


@cute.kernel
def blocks_kernel(x: cute.Tensor, values: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor):
    """``fp8_block`` of every 8-column chunk of ``x`` (thread i: chunk i), 16 lanes a block."""
    rows, columns = x.shape
    chunks = columns // 8
    c = cute.arch.block_idx()[0] * THREADS + cute.arch.thread_idx()[0]
    row = cutlass.min(c // chunks, rows - 1)
    live = c < rows * chunks
    v = cute.make_rmem_tensor((8,), Float32)
    for e in cutlass.range_constexpr(8):
        v[e] = Float32(0.0)
        if live:
            v[e] = Float32(x[row, (c - row * chunks) * 8 + e])
    words, pairs, scale = fp8_block([v[e] for e in range(8)])
    if live:
        for j in cutlass.range_constexpr(4):
            values[c, j] = words[j]
        for j in cutlass.range_constexpr(2):
            codes[c, j] = pairs[2 * j] | (pairs[2 * j + 1] << 16)
        if c % 16 == 0:
            scales[c // 16] = scale


@cute.jit
def run_blocks(x: cute.Tensor, values: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor,
               stream: cuda.CUstream):  # fmt: skip
    grid = (-(-cute.size(values, mode=[0]) // THREADS), 1, 1)
    blocks_kernel(x, values, codes, scales).launch(grid=grid, block=(THREADS, 1, 1), stream=stream)


@jit_cache(persistent=False)
def compile_blocks(rows: int, columns: int, gpu_arch: str):
    chunks = rows * columns // 8
    return compile_tvm_ffi(
        run_blocks,
        make_fake_compact_tensor(BFloat16, (rows, columns)),
        make_fake_compact_tensor(Int32, (chunks, 4)),
        make_fake_compact_tensor(Int32, (chunks, 2)),
        make_fake_compact_tensor(Float32, (chunks // 16,)),
        name="fp8_blocks",
        gpu_arch=gpu_arch,
    )


def activation_rows(columns: int) -> torch.Tensor:
    """Random rows of several magnitudes, then edge rows: E4M3 rounding ties at unit scale,
    zeros, a tiny block below the divisor floor, huge values, an infinity and outliers."""
    gen = torch.Generator().manual_seed(columns)
    random = torch.randn(32, columns, generator=gen) * torch.logspace(-20, 20, 32)[:, None]
    x = torch.randn(8, columns, generator=gen)
    # amax 448 gives scale 1: odd multiples of half an E4M3 step are ties to even.
    steps = 2.0 ** torch.randint(-6, 8, (columns,), generator=gen).float() / 16
    x[0] = (2 * torch.randint(16, 32, (columns,), generator=gen) + 1) * steps
    x[0, ::BLOCK_K] = 448.0
    x[1] = 0
    x[1, BLOCK_K + 3] = -0.0
    x[2, :BLOCK_K] = 1e-12  # the divisor's floor, not the scale
    x[2, BLOCK_K : 2 * BLOCK_K] = 1e-40  # bf16 subnormals
    x[3] *= 3e37
    x[4, 7] = float("inf")
    x[5, ::17] *= 1000
    x[6, ::2] = -x[6, 1::2]
    return torch.cat([random, x])


def test_device_quantizer_matches_the_oracle(gpu_hardware):
    x = activation_rows(512).cuda().bfloat16().contiguous()
    rows, columns = x.shape
    chunks = rows * columns // 8
    values = torch.empty(chunks, 4, device="cuda", dtype=torch.int32)
    codes = torch.empty(chunks, 2, device="cuda", dtype=torch.int32)
    scales = torch.empty(chunks // 16, device="cuda")
    quantize = compile_blocks(rows, columns, gpu_hardware.gpu_arch)
    quantize(x, values, codes, scales)
    expected_codes, expected_scales = fp8_experts.quantize_rows(x)
    assert torch.equal(
        codes.view(torch.uint8).view(rows, -1), expected_codes.view(torch.uint8).flatten(-2)
    )
    assert torch.equal(scales.view(torch.int32), expected_scales.flatten().view(torch.int32))
    decoded = expected_codes.flatten(-2).to(torch.bfloat16)
    assert torch.equal(
        values.view(torch.bfloat16).view(rows, -1).view(torch.int16), decoded.view(torch.int16)
    )
    # Unlike torch.amax, the device reduction ignores NaNs. The element itself must
    # remain nonfinite rather than silently becoming zero or poisoning its neighbours.
    x.fill_(1)
    x[0, 13] = torch.nan
    quantize(x, values, codes, scales)
    first = values.view(torch.bfloat16).view(rows, columns)[0, :BLOCK_K]
    assert torch.isfinite(scales[0]) and first.isnan().sum() == 1 and first[13].isnan()


def sparse_moe(moe: ref.Moe) -> ref.Moe:
    (gu, gu_scale), (down, down_scale) = map(sparse_fp8_projection, (moe.gate_up, moe.down))
    return replace(moe, gate_up=gu, down=down, gate_up_scale=gu_scale, down_scale=down_scale)


def streams(c: ref.Qwen4Config) -> torch.Tensor:
    h = torch.randn(c.hc_size, device="cuda").bfloat16()
    h.view(4, -1).mul_(h.new_tensor([0.01, 0.125, 2.0, 10.0])[:, None])
    return h


def check_experts(c, stage, moe, *, exact: bool) -> None:
    """The routed slots against the oracle on the kernel's own inputs; the inject reduction
    (HF FP8: routed terms in fp32, one bf16 rounding, then the shared expert) bit for bit."""
    k, h, i = c.experts_per_token, c.hidden_size, c.moe_intermediate_size
    x = stage.launch.values("mixed").bfloat16()
    ids = stage.launch.values("expert_ids").long()
    route = stage.launch.values("route_weights").bfloat16()
    activations = stage.launch.values("activations").bfloat16().view(k + 1, i)
    terms = stage.launch.values("weighted_down").view(k + 1, h)
    # Relative tolerances in units of BF16 epsilon, not ULP counts: dense dots also
    # allow for a different FP32 reduction order before the BF16 activation rounds.
    tol = {"rtol": 2**-7, "atol": 1e-6} if exact else {"rtol": 2**-6, "atol": 1e-4}
    for s in range(k):
        e = ids[s]
        gate, up = fp8_experts.linear(x[None], moe.gate_up[e], moe.gate_up_scale[e]).chunk(2, -1)
        torch.testing.assert_close(activations[s], (F.silu(gate) * up)[0], **tol)
        down = fp8_experts.linear(activations[s, None], moe.down[e], moe.down_scale[e])
        expected = (down * route[s])[0].float()
        torch.testing.assert_close(
            terms[s], expected, **({"rtol": 0, "atol": 0} if exact else tol)
        )
    routed = torch.zeros(h, device="cuda")
    for s in range(k):
        routed += terms[s]
    y = (routed.bfloat16() + terms[k].bfloat16()).float()
    torch.testing.assert_close(stage.launch.values("y"), y, rtol=0, atol=0)


@torch.no_grad()
@pytest.mark.parametrize(
    "experts,checked,hidden,width",
    [
        (16, True, 2048, 512),
        (17, True, 2048, 512),
        (256, False, 2048, 512),
        # Odd 256-column tails: half of each row's last streamed stage is TMA zero fill.
        (16, True, 2304, 768),
        (16, False, 2048, 256),
    ],
)
def test_streamed_fp8_mlp_half_matches_the_oracle(experts, checked, hidden, width):
    c = replace(
        ref.KERNEL_TEST_CONFIG, num_experts=experts, hidden_size=hidden,
        moe_intermediate_size=width, shared_intermediate_size=width,
        layer_types=(ref.LINEAR,), ple_layers=(),
    )  # fmt: skip
    layer = ref.random_weights(c, seed=2, device="cuda").layers[0]
    # Exact dots in any summation order: the kernel must match the oracle bit for bit.
    moe = sparse_moe(layer.moe)
    bf16, fp8 = MlpHalf(c, device="cuda"), MlpHalf(c, fp8=True, checked=checked, device="cuda")
    assert fp8.launch.op.stream_fp8 and fp8.launch.op.get_name().endswith("_fp8a")
    h = streams(c)
    out, reference = torch.empty_like(h), torch.empty_like(h)
    bf16(layer.mlp_hc, layer.moe, h, reference)
    fp8(layer.mlp_hc, moe, h, out)
    # The mixer, router (including the upper experts' logits) and shared expert are unchanged.
    for name in ("mixed", "inject", "router_logits", "expert_ids", "route_weights"):
        torch.testing.assert_close(
            fp8.launch.values(name), bf16.launch.values(name), rtol=0, atol=0
        )
    k, i, hidden = c.experts_per_token, c.moe_intermediate_size, c.hidden_size
    for name, size in (("activations", i), ("weighted_down", hidden)):
        torch.testing.assert_close(
            fp8.launch.values(name)[k * size :], bf16.launch.values(name)[k * size :],
            rtol=0, atol=0,
        )  # fmt: skip
    check_experts(c, fp8, moe, exact=True)
    expected = torch.empty_like(h)
    Mixer(c, device="cuda").inject(
        h, fp8.launch.values("y").bfloat16(), fp8.launch.values("inject").bfloat16(), expected
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if checked:
        op = fp8.launch.op
        checks = op.checks()
        assert checks.channels["w"].tma == "verified", op.describe()
        assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()


@torch.no_grad()
def test_streamed_fp8_down_ignores_stale_nan_lanes():
    c = replace(
        ref.KERNEL_TEST_CONFIG, hidden_size=512, moe_intermediate_size=256,
        shared_intermediate_size=256, num_experts=1, experts_per_token=1,
        layer_types=(ref.LINEAR,), ple_layers=(),
    )  # fmt: skip
    layer = ref.random_weights(c, device="cuda").layers[0]
    moe = sparse_moe(layer.moe)
    stage = MlpHalf(c, fp8=True, device="cuda")
    launch = stage.launch
    # On one CTA, shared gate/up gathers 512 mixed values into X. Routed down then overwrites
    # only the first 256; its TMA weights are zero-filled opposite the stale NaNs in X.
    down = [row for row in launch.op.body_rows() if row[0] == DOWN and row[2] == 0]
    launch.max_ctas = 1
    launch.table = table_of([[[GATEUP, 0, c.experts_per_token], *down]], common.WORDS).cuda()
    launch.scratch.fill_(1 << 32)  # publish zero-valued inputs, including expert ID 0, for epoch 1
    width = c.moe_intermediate_size
    launch.values("mixed")[width:].fill_(torch.nan)
    x = torch.randn(1, width, dtype=torch.bfloat16, device="cuda")
    launch.values("activations")[:width].copy_(x[0])
    launch.values("route_weights")[0] = 1

    h = streams(c)
    stage(layer.mlp_hc, moe, h, torch.empty_like(h))
    expected = fp8_experts.linear(x, moe.down[0], moe.down_scale[0])[0]
    torch.testing.assert_close(
        launch.values("weighted_down")[: c.hidden_size], expected.float(), rtol=0, atol=0
    )


@torch.no_grad()
def test_streamed_fp8_mlp_half_dense_weights_in_a_graph():
    c = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=())
    layer = fp8_layer(ref.random_weights(c, seed=3, device="cuda").layers[0])
    moe = layer.moe
    stage = MlpHalf(c, fp8=True, device="cuda")
    h = streams(c)
    out = torch.empty_like(h)
    stage(layer.mlp_hc, moe, h, out)
    check_experts(c, stage, moe, exact=False)
    y = fp8_experts.moe(c, moe, stage.launch.values("mixed").bfloat16()[None])[0]
    torch.testing.assert_close(stage.launch.values("y"), y.float(), rtol=2**-6, atol=1e-3)
    ids = stage.launch.values("expert_ids").clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(layer.mlp_hc, moe, h, out)
    h.neg_()
    graph.replay()
    assert not torch.equal(ids, stage.launch.values("expert_ids"))
    expected = out.clone()
    # No other expert's codes or scales may contribute.
    poison_unselected_experts(moe, stage.launch.values("expert_ids"))
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    check_experts(c, stage, moe, exact=False)


@torch.no_grad()
@pytest.mark.parametrize("linear", [True, False], ids=["gdn", "indexed"])
def test_checked_fp8_visit_matches_both_halves_on_replay(linear):
    c = ref.KERNEL_TEST_CONFIG
    layer = fp8_layer(ref.random_weights(c, device="cuda").layers[0 if linear else 3])
    h = torch.empty(c.hc_size, dtype=torch.bfloat16, device="cuda")
    split, expected, actual = (torch.empty_like(h) for _ in range(3))
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    max_len = 8
    half = (
        gdn_half.GdnHalf(c, device="cuda")
        if linear
        else indexed_half.IndexedHalf(c, max_len=max_len, device="cuda")
    )
    mlp = MlpHalf(c, fp8=True, device="cuda")
    visit = Visit(c, linear=linear, max_len=max_len, fp8=True, checked=True, device="cuda")
    graph = torch.cuda.CUDAGraph()
    assert visit.launch.op.get_name().endswith("_fp8a")
    caches = []
    for _ in range(2):
        cache = ref.Qwen4Cache.empty(c, max_len, device="cuda")
        caches.append(
            (cache.conv[0], cache.state[0])
            if linear
            else (cache.k[0], cache.v[0], cache.index_k[0], cache.index_groups[0])
        )
    for t in range(max_len):
        pos.fill_(t)
        h.normal_()
        half(layer.attn_hc, layer.mixer, *caches[0], h, pos, split)
        mlp(layer.mlp_hc, layer.moe, split, expected)
        if t == 0:
            visit(layer, caches[1], h, pos, actual)
            checks = visit.launch.op.checks()
            assert checks.channels["w"].tma == "verified", visit.launch.op.describe()
            assert checks.liveness not in (None, "error", "possible deadlock")
        else:
            if t == 1:
                with torch.cuda.graph(graph):
                    visit(layer, caches[1], h, pos, actual)
            actual.fill_(float("nan"))
            graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_cache, expected_cache in zip(*caches, strict=True):
        torch.testing.assert_close(actual_cache, expected_cache, rtol=0, atol=0)


@torch.no_grad()
def test_fp8_runner_visits_match_halves():
    c = ref.KERNEL_TEST_CONFIG
    base = ref.random_weights(c, seed=0, device="cuda")
    weights = replace(base, layers=tuple(fp8_layer(layer) for layer in base.layers))
    caches = [ref.Qwen4Cache.empty(c, 16, device="cuda") for _ in range(2)]
    halves, visits = (
        Qwen4Megakernel(weights, cache, layer_mode=mode)
        for cache, mode in zip(caches, ("halves", "visit"))
    )
    assert all(v.launch.op.stream_fp8 for v in visits.visits.values())
    mlps = [s for s in halves.stage_runners if isinstance(s, MlpHalf)]
    assert mlps and all(m.launch.op.stream_fp8 for m in mlps)
    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    for t in range(6):
        pos.fill_(t)
        expected = halves.step(token, pos).clone()
        actual = visits.step(token, pos)
        assert torch.equal(actual, expected), t
        token.copy_(expected.argmax().view(1))
    with pytest.raises(ValueError, match="FP8 requires"):
        Qwen4Megakernel(weights, caches[0], layer_mode="staged")


@torch.no_grad()
@pytest.mark.parametrize("layer_mode", ["halves", "visit"])
def test_fp8_decode_steps_match_the_w8a8_oracle(layer_mode):
    c = ref.KERNEL_TEST_CONFIG
    base = ref.random_weights(c, device="cuda")
    weights = replace(base, layers=tuple(fp8_layer(layer) for layer in base.layers))
    weights_fp32 = fp32_copy(weights)
    baseline, cache = (ref.Qwen4Cache.empty(c, 16, device="cuda") for _ in range(2))
    decoder = Qwen4Megakernel(weights, cache, layer_mode=layer_mode)
    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    kernels = fp8_experts.KERNELS
    for step in range(4):
        pos.fill_(step)
        actual = decoder.step(token, pos)
        high = ref.forward_tokens(weights_fp32, token, pos, fp32_copy(baseline), kernels=kernels)
        expected = ref.forward_tokens(weights, token, pos, baseline, kernels=kernels)
        metrics = compare_logits(actual, expected, high)
        assert metrics["passed"], metrics
        token.copy_(expected.argmax())
