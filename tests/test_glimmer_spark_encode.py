"""Glimmer's native FP4 operands for the GB10 prefill MLP."""

import pytest
import torch
import torch.nn.functional as F

from mega_decode.glimmer import spark_gemm
from mega_decode.glimmer.dims import MLP, H
from mega_decode.glimmer.prefill_config import WIDE_ROWS
from mega_decode.glimmer.prefill_gemm import Activations, compile_activations
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv, quantize_nvfp4_kv
from tools.verify.ptx_worker import cute_ptx

from .glimmer_prefill_support import replay_live


@pytest.fixture(params=[False, True], ids=["gate-up", "swiglu-down"])
def encoder(request) -> Activations:
    return Activations.get_or_build(native=True, swiglu=request.param, **STRICT_CHECKS)


def test_spark_encoder_compiles_offline(encoder):
    ptx = cute_ptx(encoder.get_name(), (compile_activations, encoder, "sm_121a"))
    assert b".target sm_121a" in ptx and ptx.count(b".entry ") == 1
    # A replay trace must distinguish the packed encoder from BF16 QDQ.
    qdq = Activations.get_or_build(swiglu=encoder.swiglu)
    assert qdq.get_name().encode() not in ptx
    assert b"cvt.rn.satfinite.e2m1x2.f32" in ptx
    assert b"cvt.rn.satfinite.e4m3x2.f32" in ptx


def test_spark_encoder_writes_live_bytes(encoder, requires_sm100_or_sm121):
    torch.manual_seed(44)
    device = current_device()
    k = MLP if encoder.swiglu else H
    m = WIDE_ROWS + 1
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    x[0, :16] = -0.0
    x[0, :3] = x.new_tensor([0.0439453125, 0.03662109375, -0.03662109375])
    x[1].mul_(2**-24)
    x[2].mul_(2**16)
    if encoder.swiglu:
        up = torch.randn_like(x)
        inputs = x, up
        values = F.silu(x) * up
    else:
        inputs = values = x

    # A power-of-two tensor scale is exact in BF16, so the KV oracle can
    # encode the scaled values directly. ModelOpt maps input -0 to +0.
    scale = torch.tensor([1 / 64], device=device)
    expected = quantize_nvfp4_kv((values + 0.0) * 64)
    codes = x.new_empty((m, k // 2), dtype=torch.uint8)
    scales = x.new_empty((m, k // 16), dtype=torch.uint8)
    meta = torch.tensor([113, WIDE_ROWS], dtype=torch.int32, device=device)
    encode = compile_activations(encoder, requires_sm100_or_sm121.gpu_arch)

    def step():
        encode(inputs, scale, meta[1:], (codes.view(torch.bfloat16), scales))

    graph, _ = capture_graph(device, step, step)
    for live in (WIDE_ROWS, 17, 0):
        meta[1].fill_(live)
        replay_live(graph, (codes, scales), live, sentinel=0x5A5A)
        assert torch.equal(codes[:live], expected.codes[:live])
        assert torch.equal(scales[:live], expected.scales[:live].view(torch.uint8))


def test_spark_native_projection(requires_gb10):
    m, n, k = 256, 256, 768
    device = current_device()
    rng = torch.Generator(device=device).manual_seed(19)

    def operand(rows: int) -> NVFP4Planes:
        codes = torch.randint(256, (rows, k // 2), dtype=torch.uint8, generator=rng, device=device)
        scales = torch.randint(5, (rows, k // 16), generator=rng, device=device)
        return NVFP4Planes(codes, scales.to(torch.float8_e4m3fn))

    a, b = operand(m), operand(n)
    x_scale = torch.tensor([0.375], device=device)
    w_scale = torch.tensor([0.125], device=device)
    out = spark_gemm.project(
        a.codes.view(torch.float4_e2m1fn_x2),
        b.codes.view(torch.float4_e2m1fn_x2).T,
        spark_gemm.blocked(a.scales),
        spark_gemm.blocked(b.scales),
        x_scale,
        w_scale,
    )
    # Products are multiples of 1/4 and even the absolute sum fits FP32 exactly.
    dot = dequantize_nvfp4_kv(a).double() @ dequantize_nvfp4_kv(b).double().T
    expected = (dot * (x_scale * w_scale)).bfloat16()
    assert torch.equal(out, expected)
