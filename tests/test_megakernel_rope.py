"""Isolate the two RoPE rounding contracts from projection and norm reductions."""

import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.glimmer import ref as glimmer
from mega_decode.inkling import dspark
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.rope import fp32_rotate, hf_bf16_angle, hf_bf16_rotate
from mega_decode.qwen4 import ref as qwen4


@cute.kernel
def rotate(x, pos, freq, table, hf, single):
    row = cute.arch.block_idx()[0]
    i = cute.arch.thread_idx()[0]
    j = i + cute.size(freq)
    a, b = Float32(x[row, i]), Float32(x[row, j])
    c, s = hf_bf16_angle(Float32(pos[row]), freq[i])
    hf[row, i] = BFloat16(hf_bf16_rotate(a, b, c, s, upper=False))
    hf[row, j] = BFloat16(hf_bf16_rotate(b, a, c, s, upper=True))
    c, s = table[row, i], table[row, j]
    single[row, i] = BFloat16(fp32_rotate(a, b, c, s, upper=False))
    single[row, j] = BFloat16(fp32_rotate(b, a, c, s, upper=True))


@cute.jit
def probe(x, pos, freq, table, hf, single, stream: cuda.CUstream):
    rotate(x, pos, freq, table, hf, single).launch(
        grid=(cute.size(pos), 1, 1), block=(cute.size(freq), 1, 1), stream=stream
    )


@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_rope_rounding_matches_family_oracles():
    # Use the same base and rotary width so only the rounding rules differ.
    draft = dspark.DSparkConfig()
    config = qwen4.Qwen4Config(rotary_dim=draft.head_dim, rope_theta=draft.rope_theta)
    pos = torch.tensor([0, 1, 17, 1025], dtype=torch.int32, device="cuda")
    freq = qwen4.inverse_frequencies(config.rope_theta, config.rotary_dim, pos.device)
    angles = dspark.rope_angles(draft, pos)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1)
    x = torch.randn(table.shape, generator=torch.Generator().manual_seed(42)).bfloat16().cuda()
    hf, single = torch.empty_like(x), torch.empty_like(x)
    bf = make_fake_compact_tensor(BFloat16, x.shape)
    launch = compile_tvm_ffi(
        probe,
        bf,
        make_fake_compact_tensor(Int32, pos.shape),
        make_fake_compact_tensor(Float32, freq.shape),
        make_fake_compact_tensor(Float32, table.shape),
        bf,
        bf,
        name="rope_probe",
        gpu_arch=hardware(x.device).gpu_arch,
    )
    launch(x, pos, freq, table, hf, single)
    cs = qwen4.rope_cos_sin(config, pos)
    torch.testing.assert_close(hf, qwen4.rope(x, *cs), atol=0, rtol=0)
    torch.testing.assert_close(hf, glimmer.rotate(x, *cs), atol=0, rtol=0)
    expected = dspark.rope(draft, x[:, None], pos)[:, 0]
    torch.testing.assert_close(single, expected, atol=0, rtol=0)
    assert not torch.equal(hf, single)
