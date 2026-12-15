"""Sharded Glimmer checkpoints, eager HF parity and chunked FlashAttention prefill."""

import copy
import json
from dataclasses import fields

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerVisionConfig,
)

from mega_decode.glimmer import packing, ref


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


def test_weights_stage_onto_the_requested_gpu(checkpoint, tiny_model, cuda_on_cpu):
    weights = ref.load_weights(checkpoint, device=torch.device("cuda", 1))
    assert cuda_on_cpu.requested and set(cuda_on_cpu.requested) == {torch.device("cuda", 1)}
    tensors = [weights.embed, weights.lm_head, weights.norm]
    tensors += [getattr(layer, f.name) for layer in weights.layers for f in fields(layer)]
    assert all(map(cuda_on_cpu.made_for_a_gpu, tensors))
    expected = tiny_model.model.language_model.embed_tokens.weight
    torch.testing.assert_close(weights.embed, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_eager_chunks_and_decode_match_transformers(
    tiny_model, checkpoint, device, monkeypatch, request
):
    if device == "cuda":
        request.getfixturevalue("requires_cuda")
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


@pytest.fixture
def packable_checkpoint(tmp_path, seed_cpu):
    """A one-layer checkpoint with packable projections, its config and its state dict."""
    config = MuseGlimmerTextConfig(
        num_hidden_layers=1,
        hidden_size=512,
        intermediate_size=768,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        layer_types=["full_attention"],
        layer_rope_theta=[0],
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    model = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16)
    state = model.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = model.embed_tokens.weight.detach().clone()
    # An unrelated local adapter is not one of the eight decode projections.
    state[ref.TEXT_PREFIX + "layers.0.adapter.self_attn.q_proj.weight"] = torch.zeros(8, 512)
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config.to_dict()}))
    return tmp_path, config, state


def test_packed_checkpoint_shares_prefill_weights(packable_checkpoint):
    checkpoint, config, state = packable_checkpoint
    weights = ref.load_weights(checkpoint, device="cpu", pack_if=lambda _: True)
    ordinary = ref.weights_from_state_dict(config, state)
    for key, matrix in vars(ordinary.layers[0]).items():
        stored = getattr(weights.layers[0], key)
        if matrix.ndim == 2:
            assert stored.is_contiguous() and stored.shape[-2:] == (256, 64)
            stored = packing.unpack_projection(stored)
        torch.testing.assert_close(stored, matrix, rtol=0, atol=0)
    for key in ("embed", "lm_head"):
        assert torch.equal(getattr(weights, key), getattr(ordinary, key))


def test_packed_projections_land_on_the_requested_device(packable_checkpoint):
    """Packing happens after the transfer, so packed projections are on the device too."""
    checkpoint, _, _ = packable_checkpoint
    weights = ref.load_weights(checkpoint, device="meta", pack_if=lambda _: True)
    layer = weights.layers[0]
    packed = [getattr(layer, f.name) for f in fields(layer) if getattr(layer, f.name).ndim == 4]
    assert len(packed) == 8 and {t.device for t in packed} == {torch.device("meta")}


def test_packed_projections_load_onto_the_requested_gpu(
    packable_checkpoint, cuda_on_cpu, monkeypatch
):
    """On GPU 1, every transfer names GPU 1, and each projection is packed from its copy there,
    not from the checkpoint's host tensor."""
    checkpoint, _, _ = packable_checkpoint
    made_for_a_gpu = []

    def pack_projection(tensor):
        made_for_a_gpu.append(cuda_on_cpu.made_for_a_gpu(tensor))
        return packing.pack_projection(tensor)

    monkeypatch.setattr(ref, "pack_projection", pack_projection)
    gpu1 = torch.device("cuda", 1)
    ref.load_weights(checkpoint, device=gpu1, pack_if=lambda _: True)
    assert made_for_a_gpu == [True] * 8
    assert cuda_on_cpu.requested and set(cuda_on_cpu.requested) == {gpu1}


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
    # L2 bounds relative RMS without dividing by zero. Use the matching
    # norm for each budget so a single large channel cannot hide row-wide drift.
    for order in (2, torch.inf):
        scale = torch.linalg.vector_norm(precise, ord=order, dim=-1)
        slack = torch.finfo(torch.bfloat16).eps * scale
        observed = torch.linalg.vector_norm(actual - precise, ord=order, dim=-1)
        baseline = torch.linalg.vector_norm(eager - precise, ord=order, dim=-1)
        assert (observed <= 2 * baseline + slack).all(), (observed, baseline, slack)


@torch.no_grad()
def test_flash_prefill_suffix_rewrite_and_last_logits(requires_cuda, tiny_model, checkpoint):
    weights = ref.load_weights(checkpoint, device="cuda")
    cache = ref.Cache.empty(weights.config, 32, device="cuda")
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
