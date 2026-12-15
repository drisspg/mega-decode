"""DFlash tap projection and assistant RMSNorm in a single cooperative launch."""

import pytest
import torch
from transformers import MuseGlimmerAssistantConfig
from transformers.models.muse_glimmer_assistant.modeling_muse_glimmer_assistant import (
    MuseGlimmerAssistantContextProjection,
)

from mega_decode.glimmer.mlp import CommitContext

from .test_glimmer_ref import assert_bf16_accuracy


@pytest.mark.parametrize("h,taps,tokens", [(256, 2, 9), (512, 2, 2), (6656, 5, 16)])
@torch.no_grad()
def test_context_replay(h, taps, tokens, requires_cuda, fp32_bf16_matmul_reductions):
    if torch.cuda.get_device_capability() not in {(10, 0), (12, 1)}:
        pytest.skip("Glimmer requires SM100 or SM121")
    config = MuseGlimmerAssistantConfig(hidden_size=h, target_layer_ids=list(range(taps)))
    with torch.device("cuda"):
        encoder = MuseGlimmerAssistantContextProjection(config).bfloat16()
    encoder.output_norm_enc.weight.uniform_(0.5, 1.5)
    x = torch.randn(tokens, taps, h, device="cuda", dtype=torch.bfloat16)
    op = CommitContext(encoder, tokens)
    op(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x)
    for _ in range(2):
        x.normal_()
        out.fill_(torch.nan)
        graph.replay()
        eager = encoder(x.flatten(1))
        raw = x.flatten(1).double() @ encoder.fc.weight.double().T
        high = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + config.rms_norm_eps)
        assert_bf16_accuracy(out, eager, high * encoder.output_norm_enc.weight.double())

    # A contiguous slice can meet the portable 16-byte ABI without meeting
    # the B200 kernel's 32-byte vector-load alignment.
    offset = x.new_empty(x.numel() + 8)[8:].view_as(x)
    offset.copy_(x)
    expected = out.clone()
    out.fill_(torch.nan)
    assert op(offset) is out
    assert torch.equal(out, expected)
