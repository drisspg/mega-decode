"""Sharded Glimmer checkpoints, eager HF parity and chunked FlashAttention prefill."""

import copy

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

from mega_decode.glimmer import ref


@pytest.fixture
def tiny_model(seed_cpu) -> MuseGlimmerForConditionalGeneration:
    config = MuseGlimmerConfig(
        text_config=MuseGlimmerTextConfig(
            num_hidden_layers=4,
            hidden_size=96,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=5,
            vocab_size=128,
            eos_token_id=1,
            bos_token_id=2,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        ),
        vision_config=MuseGlimmerVisionConfig(
            num_hidden_layers=1, hidden_size=64, intermediate_size=64, num_attention_heads=4
        ),
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    model = MuseGlimmerForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    # Distinguish all four centered norms and the final uncentered one.
    with torch.no_grad():
        for name, weight in model.model.language_model.named_parameters():
            if name.endswith("norm.weight"):
                weight.normal_(1 if name == "norm.weight" else 0, 0.2)
    return model.eval()


@pytest.fixture
def checkpoint(tiny_model, tmp_path):
    tiny_model.config.to_json_file(tmp_path / "config.json")
    items = list(tiny_model.state_dict().items())
    for i in range(2):
        save_file(dict(items[i::2]), tmp_path / f"model-{i}.safetensors")
    return tmp_path


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_eager_chunks_and_decode_match_transformers(tiny_model, checkpoint, device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    tiny_model.to(device)
    # Exercise multi-block pinned transfers, including a partial final block.
    monkeypatch.setattr(ref, "STAGE_ELEMENTS", 1300)
    weights = ref.load_weights(checkpoint, device=device)
    cache = ref.Cache.empty(weights.config, 15, device=device)
    cache.k.fill_(torch.nan)
    cache.v.fill_(torch.nan)
    taps = (2, 0)
    past = None
    start = 0
    for rows in (7, 1, 4):
        ids = torch.randint(3, weights.config.vocab_size, (rows,)).to(device)
        hf = tiny_model(ids[None], cache=past, use_cache=True, output_hidden_states=True)
        logits, features = ref.forward_tokens(weights, cache, ids, start, taps=taps, eager=True)
        torch.testing.assert_close(logits, hf.logits[0].float(), rtol=0, atol=0)
        expected = torch.stack([hf.hidden_states[i + 1][0] for i in taps], dim=1)
        torch.testing.assert_close(features, expected, rtol=0, atol=0)
        start += rows
        past = hf.cache
        for i, layer in enumerate(past.layers):
            # HF discards the prefix of sliding layers; decode keeps it for rewinds.
            for actual, saved in ((cache.k, layer.keys), (cache.v, layer.values)):
                want = saved[0].transpose(0, 1)
                torch.testing.assert_close(
                    actual[i, start - len(want) : start], want, rtol=0, atol=0
                )


def test_loader_rejects_non_bf16_decoder(tiny_model):
    state = tiny_model.state_dict()
    key = "model.language_model.layers.1.self_attn.gate_proj.weight"
    state[key] = state[key].float()
    with pytest.raises(ValueError, match="gate_proj.weight: expected BF16"):
        ref.weights_from_state_dict(tiny_model.config.text_config, state)


def assert_bf16_accuracy(actual: torch.Tensor, eager: torch.Tensor, precise: torch.Tensor) -> None:
    # Flash normalizes online, unlike eager's BF16 probability matrix. Compare every
    # row to HF with promoted weights, allowing another eager error budget and one
    # BF16 rounding at that row's scale for the different reduction order.
    scale = precise.abs().amax(-1)
    slack = torch.finfo(torch.bfloat16).eps * scale
    for error in (torch.amax, torch.mean):
        observed = error((actual - precise).abs(), dim=-1)
        baseline = error((eager - precise).abs(), dim=-1)
        assert (observed <= 2 * baseline + slack).all(), (observed, baseline, slack)


@torch.no_grad()
def test_flash_prefill_suffix_rewrite_and_last_logits(requires_cuda, tiny_model, checkpoint):
    weights = ref.load_weights(checkpoint)
    cache = ref.Cache.empty(weights.config, 32)
    cache.k.fill_(torch.nan)
    cache.v.fill_(torch.nan)
    ids = torch.randint(3, weights.config.vocab_size, (19,)).cuda()
    _, empty = ref.forward_tokens(weights, cache, ids[:13], 0)
    assert empty.shape == (13, 0, weights.config.hidden_size)
    start = 9  # Replace a tentative suffix after the sliding window has advanced.
    ids[start:] = ids[start:].flip(0)
    taps = (0, 2)
    logits, features = ref.forward_tokens(
        weights, cache, ids[start:], start, taps=taps, last_only=True
    )
    eager = tiny_model.cuda()(ids[None], output_hidden_states=True)
    precise = copy.deepcopy(tiny_model).double()(ids[None], output_hidden_states=True)
    assert logits.shape == (1, weights.config.vocab_size)
    assert_bf16_accuracy(logits, eager.logits[0, -1:], precise.logits[0, -1:])
    for j, layer in enumerate(taps):
        assert_bf16_accuracy(
            features[:, j],
            eager.hidden_states[layer + 1][0, start:],
            precise.hidden_states[layer + 1][0, start:],
        )
