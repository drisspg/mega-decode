"""W8A8 reference: activation rounding, block-scaled dot products and FP32 accumulation."""

import torch

from mega_decode.qwen4 import fp8_experts


def test_activation_codes_and_unfloored_scale():
    # Unit scale exposes nearest-even ties on both sides; another K block in the same
    # row uses a different scale. A tiny block floors the divisor but not its output scale.
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    x[0, :4] = torch.tensor([448.0, 1.0625, 1.1875, -1.1875])
    x[0, 128:] = x[0, :128] / 2
    x[1, 128] = 1e-12
    q, s = fp8_experts.quantize_rows(x)
    assert torch.equal(q[0, :, :4].float(), torch.tensor([[448, 1, 1.25, -1.25]] * 2))
    assert torch.equal(s[0], torch.tensor([1, 0.5]))
    assert s[1, 0] == 0 and q[1, 0].float().count_nonzero() == 0
    torch.testing.assert_close(s[1, 1], x[1, 128].float() / 448, atol=0, rtol=1e-7)
    assert q[1, 1, 0].float() == 1


def test_projection_scales_each_dot_block_before_output_rounding():
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(5, 384, generator=generator, dtype=torch.bfloat16)
    w = (torch.randn(256, 384, generator=generator) * 32).to(torch.float8_e4m3fn)
    s = 0.001 + torch.rand(2, 3, generator=generator) * 0.02
    codes, act_s = fp8_experts.quantize_rows(x)
    exact_x = (codes.double() * act_s.double().unsqueeze(-1)).flatten(-2)
    exact_w = w.double() * s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    high = exact_x @ exact_w.T
    actual = fp8_experts.linear(x, w, s)
    # Raw E4M3 dots accumulate in FP32; only the final cast loses BF16 precision.
    allowance = (exact_x.abs() @ exact_w.abs().T) * (384 * torch.finfo(torch.float32).eps)
    assert (
        (actual.double() - high).abs() <= (high.bfloat16().double() - high).abs() + allowance
    ).all()


def test_oracle_fuses_weight_rescaling_into_running_sum():
    x = torch.zeros(1, 256, dtype=torch.bfloat16)
    x[:, ::128] = 3
    w = torch.zeros(128, 256)
    w[:, 0], w[:, 128] = 3, -3
    s = torch.full((1, 2), 1 / 7)
    actual = fp8_experts.linear(x, w.to(torch.float8_e4m3fn), s)
    # First block rounds its product. Subtracting the second in an FMA retains that
    # first rounding error; summing two independently rounded products would yield zero.
    scale = torch.tensor(3.0) * (1.0 / 448)
    product = ((448 * 3) * scale).double() * s[0, 0].double()
    residual = (product.float().double() - product).bfloat16()
    assert residual != 0 and torch.equal(actual, residual.expand_as(actual))
