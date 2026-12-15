"""DFlash context projections: one graph node, all layers and only the selected slots."""

import pytest
import torch
import torch.nn.functional as F
from transformers import MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel

from mega_decode.glimmer import ref
from mega_decode.glimmer.commit_kv import CommitKV
from mega_decode.megakernel.bench_support import capture

from .test_glimmer_ref import assert_bf16_accuracy


@pytest.mark.usefixtures("requires_cuda", "fp32_bf16_matmul_reductions")
@pytest.mark.parametrize(
    "h,heads,layers,tokens", [(512, 2, 1, 2), (512, 2, 5, 7), (6656, 8, 5, 16)]
)
@torch.no_grad()
def test_commit_kv_replay(h, heads, layers, tokens):
    torch.manual_seed(14)
    config = MuseGlimmerAssistantConfig(
        hidden_size=h,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=128,
        target_layer_ids=[0],
    )
    with torch.device("cuda"):
        model = MuseGlimmerAssistantModel._from_config(config, dtype=torch.bfloat16).eval()
    for layer in model.layers:
        layer.self_attn.k_norm.weight.uniform_(0.25, 1.5)
    cache = ref.Cache.empty(config, 1031, device="cuda")
    commit = CommitKV(model, cache, tokens)
    x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    stride = 2 if tokens == 7 else 1
    positions = torch.arange(tokens * stride, device="cuda")[::stride]
    graph = capture(lambda: commit(x, positions), reps=1, device=x.device).graph
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(events) == 1 and "commit_kv" in events[0].name

    for start in (cache.max_len - 2 * tokens + 1, 0):
        positions.copy_(start + 2 * torch.arange(tokens, device="cuda"))
        x.normal_()
        x[0].mul_(2**-9)  # Make the K norm epsilon matter.
        cache.k.fill_(torch.nan)
        cache.v.fill_(torch.nan)
        graph.replay()
        untouched = torch.ones(cache.max_len, device="cuda", dtype=torch.bool)
        untouched[positions] = False
        assert cache.k[:, untouched].isnan().all() and cache.v[:, untouched].isnan().all()

        cos, sin = model.rotary_emb(x, positions[:, None])
        angle = (positions[:, None, None] * model.rotary_emb.inv_freq.double()).repeat(1, 1, 2)
        shape = (tokens, heads, 128)
        for i, layer in enumerate(model.layers):
            a = layer.self_attn
            eager_k = ref.rotate(a.k_norm(a.k_proj(x).view(shape)), cos, sin)
            eager_v = a.v_proj(x).view(shape)
            k = F.linear(x.double(), a.k_proj.weight.double()).view(shape)
            k = F.rms_norm(k, (128,), a.k_norm.weight.double(), config.rms_norm_eps)
            precise_k = ref.rotate(k, angle.cos(), angle.sin())
            precise_v = F.linear(x.double(), a.v_proj.weight.double()).view(shape)
            assert_bf16_accuracy(cache.k[i, positions], eager_k, precise_k)
            assert_bf16_accuracy(cache.v[i, positions], eager_v, precise_v)
