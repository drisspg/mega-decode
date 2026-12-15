"""The cooperative MLP launch composes mixer → routed and shared MoE → mixer injection."""

import os
import subprocess
import sys
from dataclasses import replace
from tempfile import TemporaryDirectory

import cutlass
import pytest
import torch
from cutlass import Float32, cute
from cutlass.base_dsl.common import DSLCudaRuntimeError

from mega_decode.megakernel.constants import COMPUTE_WARPS
from mega_decode.megakernel.launch import deal, table_of
from mega_decode.megakernel.regmath import group_sum
from mega_decode.megakernel.tagged import nanosleep
from mega_decode.qwen4 import common, geometry, ref
from mega_decode.qwen4.mixer_kernel import Mixer
from mega_decode.qwen4.mlp_half import MlpHalf, compile_mlp_half
from mega_decode.qwen4.moe_kernel import Moe


@pytest.mark.parametrize("experts,checked", [(16, True), (17, True), (256, False)])
def test_mlp_half_matches_stages_on_changing_routes(requires_sm100, experts, checked):
    c = ref.KERNEL_TEST_CONFIG
    if experts != c.num_experts:
        c = replace(c, num_experts=experts, layer_types=(ref.LINEAR,), ple_layers=())
    layer = ref.random_weights(c, seed=2, device="cuda").layers[0]
    stage, mixer, moe = (
        MlpHalf(c, checked=checked, device="cuda"),
        Mixer(c, device="cuda"),
        Moe(c, device="cuda"),
    )
    generator = torch.Generator(device="cuda").manual_seed(17)
    h = torch.randn(c.hc_size, generator=generator, device="cuda").bfloat16()
    # Independent normalizations matter to a mixer of streams with very different norms.
    h.view(4, -1).mul_(h.new_tensor([0.01, 0.125, 2.0, 10.0])[:, None])
    out, expected = torch.empty_like(h), torch.empty_like(h)
    x, inject, y = (h.new_empty(n) for n in (c.hidden_size, c.hc_count, c.hidden_size))
    hc, weights = layer.mlp_hc, layer.moe

    def oracle():
        mixer.pre(hc, h, x, inject)
        moe(weights, x, y)
        mixer.inject(h, y, inject, expected)

    def compare():
        # Since the GEMV, routing and mixer accumulation orders are unchanged, require bits.
        torch.testing.assert_close(stage.launch.values("mixed"), x.float(), rtol=0, atol=0)
        torch.testing.assert_close(stage.launch.values("inject"), inject.float(), rtol=0, atol=0)
        torch.testing.assert_close(
            stage.launch.values("router_logits"), moe.logits.float(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            stage.launch.values("expert_ids").int(), moe.ids, rtol=0, atol=0
        )
        torch.testing.assert_close(
            stage.launch.values("route_weights"), moe.weights.float(), rtol=0, atol=0
        )
        torch.testing.assert_close(stage.launch.values("y"), y.float(), rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    oracle()
    stage(hc, weights, h, out)
    compare()
    ids = moe.ids.clone()
    previous = compile_mlp_half.cache_info()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(hc, weights, h, out)
    h.neg_()
    oracle()
    assert not torch.equal(ids, moe.ids)
    # No other expert may contribute, even if its unselected payload is a NaN.
    unused = torch.ones(experts, device="cuda", dtype=torch.bool)
    unused[moe.ids.long()] = False
    weights.gate_up.masked_fill_(unused[:, None, None], float("nan"))
    weights.down.masked_fill_(unused[:, None, None], float("nan"))
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        compare()
    after = compile_mlp_half.cache_info()
    assert after.currsize == previous.currsize and after.hits == previous.hits + 1
    if checked:
        op = stage.launch.op
        checks = op.checks()
        assert checks.channels["w"].tma == "verified", op.describe()
        assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()
        # The cooperative launch must reject a nonresident grid. Only pad rows: even a
        # broken, noncooperative implementation could finish this test without spinning.
        launch = stage.launch
        launch.max_ctas *= 128
        launch.table = launch.table.new_full((launch.max_ctas, launch.table.shape[1]), -1)
        # A disk-loaded TVM-FFI artifact returns the driver code via RuntimeError.
        with pytest.raises((DSLCudaRuntimeError, RuntimeError), match=r"\b720\b"):
            stage(hc, weights, h, out)


def test_fp8_mlp_half_matches_expanded_weights_on_replay(requires_qwen4_gpu, monkeypatch):
    # SM100 has its own W8A8 coverage; exercise the direct GB10 W8A16 schedule here.
    monkeypatch.setattr(geometry, "streams_fp8", lambda device: False)
    c = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=())
    layer = ref.random_weights(c, seed=2, device="cuda").layers[0]
    gen = torch.Generator(device="cuda").manual_seed(17)

    def quantize(w):
        e, m, k = w.shape
        shape = (e, m // ref.FP8_BLOCK, k // ref.FP8_BLOCK)
        scale = (torch.rand(shape, device="cuda", generator=gen) + 0.5) / 256
        return (w * 256).to(torch.float8_e4m3fn), scale

    gate, gs = quantize(layer.moe.gate_up)
    down, ds = quantize(layer.moe.down)
    weights = replace(layer.moe, gate_up=gate, gate_up_scale=gs, down=down, down_scale=ds)
    expanded = replace(
        layer.moe, gate_up=ref.expert_matrix(gate, gs), down=ref.expert_matrix(down, ds)
    )
    stage, oracle = MlpHalf(c, fp8=True, device="cuda"), MlpHalf(c, device="cuda")
    h = torch.randn(c.hc_size, device="cuda", generator=gen).bfloat16()
    out, expected = torch.empty_like(h), torch.empty_like(h)
    stage(layer.mlp_hc, weights, h, out)
    ids = stage.launch.values("expert_ids").clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage(layer.mlp_hc, weights, h, out)
    for _ in range(2):
        h.neg_()
        oracle(layer.mlp_hc, expanded, h, expected)
        graph.replay()
        # FP8 rounds each scaled weight before the same FMA and reduction tree as BF16.
        for key in ("expert_ids", "activations", "weighted_down", "y"):
            torch.testing.assert_close(
                stage.launch.values(key), oracle.launch.values(key), rtol=0, atol=0
            )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert not torch.equal(ids, stage.launch.values("expert_ids"))
        ids = stage.launch.values("expert_ids").clone()


@cute.jit
def delayed_scale_sum(red, csync, vals, slot: cutlass.Constexpr, warp, lane):
    """SCALE's single-value cta_sum with a late reader of the warp partials."""
    partial = group_sum(vals[0], 32)
    if lane == 0:
        red[slot, warp, 0] = partial
    csync.sync()
    if warp == 0:
        nanosleep(500_000)
    total = Float32(0)
    for w in cutlass.range_constexpr(COMPUTE_WARPS):
        total += red[slot, w, 0]
    return (total,)


def test_mlp_half_routes_on_small_grids(requires_sm100):
    # A dependency on a later tile of the same CTA would hang the CUDA context, so bound
    # the whole subprocess rather than relying on Python to interrupt a device synchronize.
    subprocess.run([sys.executable, __file__], timeout=120, check=True)


def run_small_grids():
    c = replace(ref.KERNEL_TEST_CONFIG, num_experts=256, layer_types=(ref.LINEAR,), ple_layers=())
    layer = ref.random_weights(c, seed=2, device="cuda").layers[0]
    stage = MlpHalf(c, device="cuda")
    launch = stage.launch
    rows = common.half_rows(launch.op, launch.op.body_rows())
    h = layer.mlp_hc.norm.new_empty(c.hc_size).normal_(generator=torch.Generator(device="cuda"))
    out, expected = torch.empty_like(h), torch.empty_like(h)
    scales = h.new_empty(c.hc_count)
    Mixer(c, device="cuda").pre(layer.mlp_hc, h, h.new_empty(c.hidden_size), scales)
    stage(layer.mlp_hc, layer.moe, h, expected)
    torch.cuda.synchronize()
    # 64 router tiles: even the largest of these grids deals >1 tile to their first CTA.
    for ctas in (1, 7, 32):
        launch.max_ctas = ctas
        launch.table = table_of(deal(rows, ctas), common.WORDS).to(h.device)
        out.fill_(torch.nan)
        print(f"Running MLP half with {ctas} CTAs", flush=True)
        stage(layer.mlp_hc, layer.moe, h, out)
        # With one CTA, all four SCALE rows execute successively on the same compute warps.
        torch.testing.assert_close(launch.values("inject"), scales.float(), rtol=0, atol=0)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), ctas


if __name__ == "__main__":
    # The JIT cache key cannot see the patched reduction. Never reuse or publish it elsewhere.
    with TemporaryDirectory() as cache:
        os.environ["WARPDRIVE_CACHE_DIR"] = cache
        common.cta_sum = delayed_scale_sum
        run_small_grids()
