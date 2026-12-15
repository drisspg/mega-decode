"""B200 T16 verification from a FlashAttention prefill, without a checkpoint."""

import copy

import pytest
import torch
from transformers import DynamicCache, MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import layer, packing, ref, runner

from .test_glimmer_layer import capture_layer_graph
from .test_glimmer_ref import assert_bf16_accuracy

TAPS = (1, 0)


def oracle(
    model: MuseGlimmerTextModel, x: torch.Tensor, cache: ref.Cache, start: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Start both oracles from the same rounded embeddings and committed KV."""

    def prefix(t: torch.Tensor) -> torch.Tensor:
        return t[:start].transpose(0, 1)[None].to(model.dtype)

    past = DynamicCache(
        [(prefix(k), prefix(v)) for k, v in zip(cache.k, cache.v, strict=True)],
        config=model.config,
    )
    out = model(inputs_embeds=x[None].to(model.dtype), cache=past, output_hidden_states=True)
    taps = torch.stack([out.hidden_states[i + 1][0] for i in TAPS], dim=1)
    # HF retains only window - 1 rows on the sliding layer, including this block.
    keys = torch.stack([state.keys[0, :, -len(x) :] for state in past.layers])
    values = torch.stack([state.values[0, :, -len(x) :] for state in past.layers])
    return taps, keys.transpose(1, 2), values.transpose(1, 2)


@pytest.mark.usefixtures("seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory")
@torch.no_grad()
def test_t16_prefill_and_replay_after_rejection(record_compiles):
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 148:
        pytest.skip("requires a 148-SM B200")
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=23,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        layer_rope_theta=[500000.0, 0],
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = hf.embed_tokens.weight
    for name, weight in state.items():
        if name.endswith("layernorm.weight"):
            weight.normal_(0, 0.2)
    # The final tap is the residual before the model's output norm.
    hf.norm = torch.nn.Identity()
    precise = copy.deepcopy(hf).double()
    cache = ref.Cache.empty(config, 48)
    ordinary = runner.Target(ref.weights_from_state_dict(config, state), cache, 16, TAPS)
    projection_names = [name for name in state if name.endswith("_proj.weight")]
    for name in projection_names:
        original = state[name]
        state[name] = packing.pack_projection(original)
        assert torch.equal(packing.unpack_projection(state[name]), original)
    weights = ref.weights_from_state_dict(config, state, packed=True)
    target = runner.Target(weights, cache, 16, TAPS)
    stack = target.layers
    assert stack.op.split_kv
    matrices = [w for projections, *_ in stack.layers for w in projections]
    assert all(w.is_contiguous() and w.shape[-2:] == (256, 64) for w in matrices)
    packed = {state[name].data_ptr() for name in projection_names}
    assert {w.data_ptr() for w in matrices} == packed
    listed = set(target.kernels())
    assert len(listed) == 1 and listed != set(ordinary.kernels())
    calls = record_compiles(layer)

    ids = torch.arange(16, device="cuda")
    x = hf.embed_tokens(ids)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    graph, features = capture_layer_graph(stack, x, pos)
    assert calls == listed

    cache.k.fill_(torch.nan)
    cache.v.fill_(torch.nan)
    # Reject four tentative rows, then rewind across the sliding-window boundary.
    for start in (0, 16, 28, 19):
        ids.add_(16)
        x.copy_(hf.embed_tokens(ids))
        eager = oracle(hf, x, cache, start)
        high = oracle(precise, x, cache, start)
        end = start + len(ids)
        saved = cache.k.clone(), cache.v.clone()
        if start == 0:
            _, actual = ref.forward_tokens(weights, cache, ids, start, taps=TAPS)
        else:
            # Cross uint32 wrap and the signed boundary in checked replays,
            # not in the graph's warm-up. Every cohort adds eight per layer.
            if start == 16:
                stack.state.fill_(-8)
            elif start == 28:
                stack.state.fill_(2**31 - 8)
            pos.fill_(start)
            features.fill_(torch.nan)
            for scratch in stack.scratch:
                scratch.fill_(torch.nan)
            graph.replay()
            actual = features
            assert torch.equal(x, actual[:, 0])
        assert_bf16_accuracy(actual, eager[0], high[0])
        for now, before, low, exact in zip(
            (cache.k, cache.v), saved, eager[1:], high[1:], strict=True
        ):
            assert_bf16_accuracy(now[:, start:end], low, exact)
            before[:, start:end] = now[:, start:end]
            torch.testing.assert_close(now, before, rtol=0, atol=0, equal_nan=True)
