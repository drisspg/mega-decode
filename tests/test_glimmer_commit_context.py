"""DFlash-2 tap projection and assistant RMSNorm in BF16 and W4A16_NVFP4."""

import pytest
import torch

from mega_decode.glimmer import modelopt, ref
from mega_decode.glimmer.dflash import DFlash2Config, _rms_norm, dflash2_weights_from_state_dict
from mega_decode.glimmer.mlp import CommitContext, compile_projection

from .test_glimmer_dflash import dequant_nvfp4, make_dflash2_state
from .test_glimmer_ref import assert_bf16_accuracy


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    "h,taps,tokens,sequences",
    [
        (256, 1, 2, 1),
        (256, 2, 9, 1),
        (512, 2, 2, 1),
        (512, 2, 7, 3),
        (512, 2, 9, 9),  # More than one block of rows, with an incomplete final MMA.
        (6656, 5, 16, 1),
        (6656, 5, 16, 9),
    ],
)
@torch.no_grad()
def test_context_replay(
    quantized, h, taps, tokens, sequences, requires_sm100_or_sm121, fp32_bf16_matmul_reductions
):
    torch.manual_seed(17)
    config = DFlash2Config(
        hidden_size=h,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=256,
        mask_token_id=255,
        target_layer_ids=tuple(range(taps)),
        selector_rank=32,
        selector_top_k=8,
    )
    state = make_dflash2_state(config, quantized=quantized, device="cuda")
    weights = dflash2_weights_from_state_dict(config, state, quantized=quantized)

    rows = sequences * tokens
    x = torch.randn(rows, taps, h, device="cuda", dtype=torch.bfloat16)
    op = CommitContext(weights, tokens, sequences=sequences)
    op(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x)

    w_high = (
        dequant_nvfp4(weights.fc, torch.float64)
        if isinstance(weights.fc, modelopt.NVFP4)
        else weights.fc.double()
    )
    for _ in range(2):
        x.normal_()
        x[0].mul_(2**-9)  # RMSNorm must not hide an incorrect projection scale.
        out.fill_(torch.nan)
        graph.replay()
        eager = _rms_norm(
            ref.linear(x.flatten(1), weights.fc), weights.hidden_norm, config.rms_norm_eps
        )
        raw = x.flatten(1).double() @ w_high.T
        high = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + config.rms_norm_eps)
        assert_bf16_accuracy(out, eager, high * weights.hidden_norm.double())

    # A contiguous slice can meet the portable 16-byte ABI without meeting
    # the B200 kernel's 32-byte vector-load alignment.
    offset = x.new_empty(x.numel() + 8)[8:].view_as(x)
    offset.copy_(x)
    expected = out.clone()
    out.fill_(torch.nan)
    assert op(offset) is out
    assert torch.equal(out, expected)

    if rows == 144:
        # Halving this batch halves the number of row blocks, not their tile size.
        misses = compile_projection.cache_info().misses
        half = CommitContext(weights, tokens // 2, sequences=sequences)
        assert torch.equal(half(x[:72]), expected[:72])
        assert compile_projection.cache_info().misses == misses

    x[1:tokens].fill_(torch.nan)
    graph.replay()
    assert out[1:tokens].isnan().all()
    assert torch.equal(out[0], expected[0])
    assert torch.equal(out[tokens:], expected[tokens:])
