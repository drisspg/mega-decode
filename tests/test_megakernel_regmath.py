"""BF16 rounding at FP32 bit boundaries, including NaNs produced by CUDA arithmetic."""

import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import Float32, cute

from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.regmath import bf16_round, sigmoid_gate_bf16, swiglu


@cute.kernel
def round_kernel(x, rounded, activated, gated):
    i = cute.arch.thread_idx()[0]
    rounded[i] = bf16_round(x[i])
    activated[i] = Float32(swiglu(x[i], Float32(1)))
    gated[i] = Float32(sigmoid_gate_bf16(x[i], Float32(0)))


@cute.jit
def probe(x, rounded, activated, gated, stream: cuda.CUstream):
    round_kernel(x, rounded, activated, gated).launch(
        grid=(1, 1, 1), block=(cute.size(x), 1, 1), stream=stream
    )


@jit_cache(persistent=False)
def compile_probe(size: int, gpu_arch: str):
    vector = make_fake_compact_tensor(Float32, (size,))
    return compile_tvm_ffi(
        probe, vector, vector, vector, vector, name="regmath_probe", gpu_arch=gpu_arch
    )


@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_bf16_round():
    magnitudes = [
        0,
        1,
        0x8000,
        0x8001,
        0x007FFFFF,  # zero and subnormals
        0x3F808000,
        0x3F818000,  # even and odd ties
        0x7F7F7FFF,
        0x7F7F8000,
        0x7F7FFFFF,
        0x7F800000,  # overflow and infinity
        0x7F800001,
        0x7F807FFF,
        0x7F808000,  # payload only in the discarded bits
        0x7FFF7FFF,
        0x7FFF8000,
        0x7FFFFFFF,  # carry out of the exponent
    ]
    bits = [sign | m for sign in (0, 0x80000000) for m in magnitudes]
    x = torch.tensor(bits, dtype=torch.uint32).view(torch.float32).cuda()
    rounded, activated, gated = (torch.empty_like(x) for _ in range(3))
    compile_probe(x.numel(), hardware(x.device).gpu_arch)(x, rounded, activated, gated)
    nan = x.isnan()
    expected = x[~nan].bfloat16().float()
    assert torch.equal(rounded[~nan].view(torch.int32), expected.view(torch.int32))
    assert (rounded[nan].view(torch.int32) == 0x7FFF0000).all()
    for result in (activated, gated):
        assert result[nan].isnan().all()
