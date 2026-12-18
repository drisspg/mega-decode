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
    "h,heads,layers,tokens,sequences",
    [(512, 2, 1, 2, None), (512, 2, 5, 7, None), (512, 2, 5, 7, 3), (6656, 8, 5, 16, None)],
)
@torch.no_grad()
def test_commit_kv_replay(h, heads, layers, tokens, sequences):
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
    cache = ref.Cache.empty(config, 1031, device="cuda", sequences=sequences)
    commit = CommitKV(model, cache, tokens)
    rows = tokens * (sequences or 1)
    x = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
    stride = 2 if tokens == 7 else 1
    positions = torch.arange(rows * stride, device=x.device)[::stride]
    graph = capture(lambda: commit(x, positions), reps=1, device=x.device).graph
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(events) == 1 and "commit_kv" in events[0].name

    keys, values = (kv.view(layers, -1, heads, 128) for kv in (cache.k, cache.v))
    row = torch.arange(rows, device=x.device)
    for start in (cache.max_len - 2 * tokens + 1, 0):
        # Each sequence writes different data at the same logical RoPE positions.
        positions.copy_(start + 2 * (row % tokens))
        slots = (row // tokens) * cache.max_len + positions
        x.normal_()
        x[0].mul_(2**-9)  # Make the K norm epsilon matter.
        cache.k.fill_(torch.nan)
        cache.v.fill_(torch.nan)
        graph.replay()
        untouched = torch.ones(keys.size(1), device=x.device, dtype=torch.bool)
        untouched[slots] = False
        assert keys[:, untouched].isnan().all() and values[:, untouched].isnan().all()

        cos, sin = model.rotary_emb(x, positions[:, None])
        angle = (positions[:, None, None] * model.rotary_emb.inv_freq.double()).repeat(1, 1, 2)
        shape = (rows, heads, 128)
        for i, layer in enumerate(model.layers):
            a = layer.self_attn
            eager_k = ref.rotate(a.k_norm(a.k_proj(x).view(shape)), cos, sin)
            eager_v = a.v_proj(x).view(shape)
            k = F.linear(x.double(), a.k_proj.weight.double()).view(shape)
            k = F.rms_norm(k, (128,), a.k_norm.weight.double(), config.rms_norm_eps)
            precise_k = ref.rotate(k, angle.cos(), angle.sin())
            precise_v = F.linear(x.double(), a.v_proj.weight.double()).view(shape)
            assert_bf16_accuracy(keys[i, slots], eager_k, precise_k)
            assert_bf16_accuracy(values[i, slots], eager_v, precise_v)
