"""Sharded Glimmer checkpoints, eager HF parity and chunked FlashAttention prefill."""

import copy
import json
from contextlib import contextmanager
from dataclasses import fields, replace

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

from mega_decode.glimmer import modelopt, packing, ref
from mega_decode.megakernel.device import capture_graph
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.kv_cache import (
    NVFP4Planes,
    bytes_per_token,
    dequantize_nvfp4_kv,
    fake_quant_kv,
)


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


@torch.no_grad()
def test_quantized_embed_tokens_loads_and_matches_dequantized_oracle(tmp_path, seed_cpu):
    config = MuseGlimmerTextConfig(
        num_hidden_layers=1,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        layer_types=["full_attention"],
        layer_rope_theta=[0],
        eos_token_id=1,
        bos_token_id=2,
    )
    model = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16)
    state = model.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = model.embed_tokens.weight.detach().clone()
    embed_name = ref.TEXT_PREFIX + "embed_tokens"
    state[embed_name + ".weight"] = torch.randint(256, (128, 64), dtype=torch.uint8)
    state[embed_name + ".weight_scale"] = torch.rand(128, 8).to(torch.float8_e4m3fn)
    state[embed_name + ".weight_scale_2"] = torch.tensor([0.021])  # [1] scalar like Glimmer 1.5
    recipes = {
        embed_name: modelopt.W4A16_RECIPE,
        "model.vision_tower.fc": {"quant_algo": "MXFP8"},
    }
    metadata = {
        "text_config": config.to_dict(),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    save_file(state, tmp_path / "model.safetensors")

    weights = ref.load_weights(tmp_path, device="cpu")
    assert isinstance(weights.embed, modelopt.NVFP4)
    assert weights.embed.weight_scale_2.shape == ()

    # Dequantize full embedding table into BF16 and verify forward_tokens matches bitwise.
    bf16_embed = weights.embed.embedding(torch.arange(config.vocab_size))
    bf16_weights = ref.Weights(
        weights.config, bf16_embed, weights.lm_head, weights.layers, weights.norm
    )
    ids = torch.tensor([3, 19, 127, 0])
    cache_q = ref.Cache.empty(config, 8, device="cpu")
    cache_b = ref.Cache.empty(config, 8, device="cpu")
    logits_q, _ = ref.forward_tokens(weights, cache_q, ids, 0, eager=True)
    logits_b, _ = ref.forward_tokens(bf16_weights, cache_b, ids, 0, eager=True)
    torch.testing.assert_close(logits_q, logits_b, rtol=0, atol=0)

    # W4A4 recipe on embed_tokens is rejected.
    state[embed_name + ".input_scale"] = torch.tensor(0.05)
    with pytest.raises(ValueError, match="embed_tokens: expected W4A16_NVFP4"):
        ref.weights_from_state_dict(config, state, recipes={embed_name: modelopt.W4A4_RECIPE})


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


@pytest.fixture
def hybrid_weights(checkpoint, request) -> ref.Weights:
    """The tiny checkpoint as a target whose second and last layers attend to every position
    without rotation, on the ``device`` the test is parametrized with."""
    device = request.getfixturevalue("device")
    if device == "cuda":
        request.getfixturevalue("requires_cuda")
    weights = ref.load_weights(checkpoint, device=device)
    config = copy.deepcopy(weights.config)
    config.layer_types = ["sliding_attention", "full_attention"] * 2
    config.layer_rope_theta = [10000.0, 0] * 2
    return replace(weights, config=config)


@pytest.fixture
def full_layers_read_as_nvfp4(monkeypatch):
    """A context in which a BF16 cache is the oracle of an NVFP4 one: its full-attention layers
    attend over their keys and values as NVFP4 would return them. Outside it attention is
    untouched, so the NVFP4 cache under test cannot hide a second quantization."""
    eager, flash = ref._eager_attention, ref.varlen_attn
    oracle = [False]

    def eager_attention(q, k, v, left):
        if oracle[0] and left < 0:
            k, v = fake_quant_kv(k), fake_quant_kv(v)
        return eager(q, k, v, left)

    def flash_attention(q, k, v, *args, window_size, **kwargs):
        if oracle[0] and window_size[0] < 0:
            k, v = fake_quant_kv(k), fake_quant_kv(v)
        return flash(q, k, v, *args, window_size=window_size, **kwargs)

    monkeypatch.setattr(ref, "_eager_attention", eager_attention)
    monkeypatch.setattr(ref, "varlen_attn", flash_attention)

    @contextmanager
    def reading():
        oracle[0] = True
        try:
            yield
        finally:
            oracle[0] = False

    return reading


def assert_stores_what_nvfp4_keeps(cache: ref.Cache, oracle: ref.Cache, length: int) -> None:
    """``cache`` holds the first ``length`` rows of the BF16 ``oracle``, its NVFP4 layers as
    that format keeps them."""
    for i, (k, v) in enumerate(zip(oracle.k, oracle.v, strict=True)):
        fmt, *stored = cache.layer(i)
        for actual, expected in zip(stored, (k, v), strict=True):
            expected = expected[:length]
            if fmt == NVFP4:
                actual, expected = dequantize_nvfp4_kv(actual), fake_quant_kv(expected)
            torch.testing.assert_close(actual[:length], expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"])
def test_nvfp4_cache_stores_only_full_attention_layers_in_nvfp4(hybrid_weights, device):
    """A hybrid target's cache keeps the sliding layers BF16 and the full-attention layers in
    zeroed NVFP4 planes at 9/32 of the bytes, reports and saves every plane, and views one
    sequence of a batch. A model without full-attention layers keeps its BF16 tensors."""
    config = hybrid_weights.config
    max_len, heads, d = 15, config.num_key_value_heads, config.head_dim
    bf16 = ref.Cache.empty(config, max_len, device="cpu")
    cache = ref.Cache.empty(config, max_len, device="cpu", kv="nvfp4")
    assert (bf16.kv_format, cache.kv_format) == (BF16, NVFP4)
    assert cache.max_len == bf16.max_len == max_len
    assert [cache.layer(i)[0] for i in range(4)] == [BF16, NVFP4] * 2
    per_token = 2 * bytes_per_token(BF16, heads, d) + 2 * bytes_per_token(NVFP4, heads, d)
    assert cache.nbytes == max_len * per_token < bf16.nbytes
    assert bf16.nbytes == bf16.k.nbytes + bf16.v.nbytes
    with pytest.raises(ValueError, match="one bf16 group"):
        cache.k  # noqa: B018
    for i in (1, 3):
        _, k, v = cache.layer(i)
        assert isinstance(k, NVFP4Planes) and not dequantize_nvfp4_kv(k).any()
        assert not dequantize_nvfp4_kv(v).any()

    views = list(cache.session_views(6))
    assert sum(t.nbytes for t in views) == 6 * per_token
    assert [tuple(t.shape) for t in views] == [
        *[(2, 6, heads, d)] * 2,
        *[(2, 6, heads, d // 2), (2, 6, heads, d // 16)] * 2,
    ]
    assert [tuple(t.shape) for t in bf16.session_views(6)] == [(4, 6, heads, d)] * 2

    batch = ref.Cache.empty(config, max_len, device="cpu", sequences=3, kv="nvfp4")
    slot = batch.slot(1)
    assert isinstance(slot, ref.Cache) and (slot.kv_format, slot.max_len) == (NVFP4, max_len)
    assert slot.nbytes * 3 == batch.nbytes
    assert slot.layer(1)[1].codes.data_ptr() == batch.layer(1)[1].codes[1].data_ptr()
    assert slot.workspace() is batch.workspace()

    config.layer_types = ["sliding_attention"] * 4
    sliding = ref.Cache.empty(config, max_len, device="cpu", kv="nvfp4")
    assert sliding.kv_format == BF16 and sliding.k.shape == bf16.k.shape
    with pytest.raises(ValueError, match="mxfp8"):
        ref.Cache.empty(config, max_len, device="cpu", kv="mxfp8")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_nvfp4_layers_attend_over_the_values_they_store(
    hybrid_weights, full_layers_read_as_nvfp4, device, monkeypatch
):
    """Prefill over an NVFP4 cache equals, bit for bit, a BF16 cache whose full-attention
    layers are read through NVFP4, across chunks, suffixes rewritten with other tokens (one
    shorter than the live rows) and dequantization in pieces; and it differs from plain
    BF16."""
    monkeypatch.setattr(ref, "DEQUANT_ROWS", 3)
    weights = hybrid_weights
    cache = ref.Cache.empty(weights.config, 15, device=device, kv="nvfp4")
    oracle = ref.Cache.empty(weights.config, 15, device=device)
    taps = (2, 0)
    ids = torch.randint(3, weights.config.vocab_size, (3, 14)).to(device)
    for start, end, i in ((0, 7, 0), (7, 8, 0), (8, 12, 0), (5, 14, 1), (3, 9, 2)):
        block = ids[i, start:end]
        logits, features = ref.forward_tokens(weights, cache, block, start, taps=taps)
        with full_layers_read_as_nvfp4():
            expected = ref.forward_tokens(weights, oracle, block, start, taps=taps)
        torch.testing.assert_close(logits, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(features, expected[1], rtol=0, atol=0)
        assert_stores_what_nvfp4_keeps(cache, oracle, end)

    plain = ref.Cache.empty(weights.config, 15, device=device)
    unquantized, _ = ref.forward_tokens(weights, plain, torch.cat((ids[0, :3], block)), 0)
    assert not torch.equal(logits, unquantized[3:])


@torch.no_grad()
def test_nvfp4_attention_quantizes_a_value_once():
    """Quantizing is not idempotent at a subnormal scale: BF16(0.006) alone in its block takes
    scale byte 1 and reads back as 3/512, which quantizing again rounds to zero. One token with
    zero queries, keys and gate returns half the value its cache holds."""
    config = MuseGlimmerTextConfig(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["full_attention"],
        layer_rope_theta=[0],
    )
    cache = ref.Cache.empty(config, 1, device="cpu", kv="nvfp4")
    q, v = (torch.zeros(1, heads * 16, dtype=torch.bfloat16) for heads in (4, 2))
    v[0, 0] = 0.006
    out = ref.attention(config, 0, cache, 0, q, torch.zeros_like(v), v, torch.zeros_like(q))

    _, _, values = cache.layer(0)
    stored = dequantize_nvfp4_kv(values)
    assert values.scales.view(torch.uint8)[0, 0, 0] == 1
    assert stored[0, 0, 0] == 3 / 512 and stored.count_nonzero() == 1
    assert not fake_quant_kv(stored).any()
    expected = torch.zeros(4, 16, dtype=torch.bfloat16)
    expected[:2, 0] = 3 / 1024  # The two query heads of the first KV head.
    assert torch.equal(out.view(4, 16).view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("device", ["cuda"])
@torch.no_grad()
def test_reference_target_verifies_over_an_nvfp4_cache(
    hybrid_weights, full_layers_read_as_nvfp4, device
):
    """The unfused verifier, replayed from a CUDA graph, appends and then overwrites a block at
    device positions in an NVFP4 cache as in a BF16 cache whose full-attention layers are read
    through NVFP4, leaving the planes prefill would."""
    weights = hybrid_weights
    taps, tokens = (0, 2), 4
    cache, prefilled = (
        ref.Cache.empty(weights.config, 16, device="cuda", kv="nvfp4") for _ in range(2)
    )
    oracle = ref.Cache.empty(weights.config, 16, device="cuda")
    oracle.k.zero_()
    oracle.v.zero_()
    ids = torch.randint(3, weights.config.vocab_size, (15,)).cuda()
    for history in (cache, prefilled):
        ref.forward_tokens(weights, history, ids[:9], 0)
    with full_layers_read_as_nvfp4():
        ref.forward_tokens(weights, oracle, ids[:9], 0)
    target = ref.ReferenceTarget(weights, cache, tokens, taps)
    expected_target = ref.ReferenceTarget(weights, oracle, tokens, taps)
    # Quantizing K and V copies nothing from the host, which a capture would reject.
    # Its warm-up writes the first replay's rows.
    block, start = ids[9 : 9 + tokens].clone(), torch.tensor(9, device="cuda")
    graph, (logits, features) = capture_graph(
        start.device, lambda: target(block, start), lambda: target(block, start)
    )
    for pos in (9, 11):
        block.copy_(ids[pos : pos + tokens])
        start.fill_(pos)
        graph.replay()
        with full_layers_read_as_nvfp4():
            expected = expected_target(block, torch.tensor(pos, device="cuda"))
        torch.testing.assert_close(logits, expected[0], rtol=0, atol=0)
        torch.testing.assert_close(features, expected[1], rtol=0, atol=0)
        end = pos + tokens
        assert_stores_what_nvfp4_keeps(cache, oracle, end)
        ref.forward_tokens(weights, prefilled, block, pos)
        for actual, saved in zip(
            cache.session_views(end), prefilled.session_views(end), strict=True
        ):
            assert torch.equal(actual.view(torch.uint8), saved.view(torch.uint8))
