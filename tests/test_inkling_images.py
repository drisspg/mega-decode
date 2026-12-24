"""Inkling image placeholders, prefill inputs and the state passed to decode."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from mega_decode.inkling import chat, prefill, ref, serve, vision
from mega_decode.inkling.batch import DecodeBatch
from mega_decode.inkling.megakernel import InklingDecoder, StepRunners
from mega_decode.inkling.spec import DecoderTargetBlock

from .image_support import data_url, gradient, image_part
from .test_inkling_megakernel_visit import assert_caches_equal, random_core_layer


def test_template_expands_user_and_tool_images_after_prefix_reuse(tmp_path):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            ref.MODEL, revision=ref.REVISIONS[ref.MODEL], local_files_only=True
        )
    except OSError:
        pytest.skip(f"{ref.MODEL} tokenizer is not in the local Hugging Face cache")
    weights = SimpleNamespace(images=vision.Images(tmp_path, torch.device("cpu")))
    cache = ref.InklingCache.empty(ref.InklingConfig(num_layers=1, num_passes=1), 8, device="cpu")
    model = SimpleNamespace(
        weights=weights, cache=cache, tokenizer=tokenizer, max_len=1024, effort="low"
    )
    server = serve.Server(SimpleNamespace(model=model), serve.Sampling())
    messages = [
        {"role": "user", "content": [image_part(gradient(40, 80)), {"type": "text", "text": "?"}]},
        {"role": "tool", "name": "read", "content": [image_part(gradient(40, 120))]},
    ]
    first, second = server.open_images(messages)
    prompt = server.render({}, messages, generation_prompt=True)
    marker = tokenizer.convert_tokens_to_ids("<|content_image|>")
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    positions = [i for i, token in enumerate(prompt) if token == marker]
    i, j = positions
    assert prompt[i + 1 : i + 4] == [*first.ids, end]
    assert prompt[j + 1 : j + 5] == [*second.ids, end]
    assert prompt == ref.chat_prompt_ids(tokenizer, messages, "low")
    assert vision.IMAGE_TOKEN_ID not in prompt
    # Same rendered template, different bytes. The old IDs must not survive in TokenPrefix.
    messages[0]["content"][0] = image_part(gradient(37, 72))
    (replacement,) = server.open_images(messages[:1])
    edited = server.render({}, messages, generation_prompt=True)
    assert edited == prompt[: i + 1] + list(replacement.ids) + prompt[i + 3 :]
    assert edited != prompt
    messages[0]["content"][-1]["text"] = "<|unused_200054|>"
    with pytest.raises(ValueError, match="image"):
        server.render({}, messages, generation_prompt=True)


@pytest.fixture
def picture(tmp_path):
    """Give the image five known post-norm vectors, so five ordinary tokens are an exact oracle."""
    config = ref.InklingConfig(
        hidden_size=16,
        num_layers=1,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=8,
        d_rel=4,
        sliding_window=8,
        rel_extent=8,
        num_experts=2,
        experts_per_token=1,
        moe_intermediate_size=16,
        vocab_size=32,
        loop_start=1,
        loop_end=1,
        num_passes=1,
    )
    layer = random_core_layer(config, 0, seed=18, device="cpu")
    gen = torch.Generator().manual_seed(8)
    images = vision.Images(tmp_path, torch.device("cpu"))
    weights = ref.InklingWeights(
        embed=torch.randn(32, 16, generator=gen).bfloat16(),
        embed_norm=torch.linspace(0.25, 2, 16).bfloat16(),
        final_norm=torch.ones(16, dtype=torch.bfloat16),
        final_query=torch.randn(16, generator=gen),
        lm_head=torch.randn(32, 16, generator=gen).bfloat16(),
        message_queries=torch.empty(0, 4, 16),
        layers=(replace(layer, w13_quant=None, w2_quant=None),),
        config=config,
        images=images,
    )
    image = images.open(data_url(gradient(40, 200)))
    image.features = ref.rms_norm(weights.embed[1:6], weights.embed_norm, config.rms_eps)
    return weights, image


@torch.no_grad()
def test_image_suffix_matches_text_embeddings_in_solo_and_batched_cache(picture, tmp_path):
    weights, image = picture
    expected = ref.InklingCache.empty(weights.config, 64, device="cpu")
    slots = ref.InklingCache.empty(weights.config, 64, device="cpu", sequences=2).slots()
    batch = DecodeBatch.__new__(DecodeBatch)
    batch.slots, batch.drafters, batch.prompt = slots, [], None
    batch.decoder = SimpleNamespace(weights=weights)
    batch.tokens = torch.zeros(2, dtype=torch.long)
    batch.prefill_chunk = 3
    solo = chat.Reference(weights, slots[1], tmp_path)
    # A cached prefix ends inside the picture. Resume across a chunk and a ring boundary.
    prefix = [7] * 14 + [1, 2]
    ref.forward_tokens(weights, torch.tensor(prefix), 0, expected)
    solo.prefill([7] * 14 + list(image.ids[:2]), 0)
    assert_caches_equal(slots[1], expected)
    for start, tokens in ((16, [3, 4, 5]), (19, [9])):
        logits = ref.forward_tokens(weights, torch.tensor(tokens), start, expected)
    actual = batch.prefill(1, [*image.ids[2:], 9], 16)
    assert torch.equal(actual, logits)
    assert_caches_equal(slots[1], expected)
    assert not any(t.any() for t in vars(slots[0]).values())


@pytest.mark.parametrize("parallel", [False, True])
def test_verifier_and_parallel_prefill_agree_on_drafter_inputs(picture, monkeypatch, parallel):
    """The image straddles the final padded verify block, including when we retry it."""
    weights, image = picture
    cache = ref.InklingCache.empty(weights.config, 64, device="cpu")
    ids = [7] * 4 + [8, *image.ids, 9]
    expected = ref.embed_tokens(weights, torch.tensor([7] * 4 + [8, 1, 2, 3, 4, 5, 9]))
    taps = torch.empty_like(expected)

    # Keep the decoder's state and feature routing; replace the two GPU launches.
    def visit(w, layer, index, h, blocks, cache, positions, out, gates, embed):
        if embed is not None:
            h.copy_(ref.embed_tokens(weights, embed.token))
        out.copy_(h)

    def head(blocks, h, *, project):
        head.normed = h
        return h.float()

    visit.tokens = 4
    decoder = InklingDecoder.__new__(InklingDecoder)
    decoder.config, decoder.weights = weights.config, weights
    decoder.block_tokens, decoder.feature_visits = 4, (0,)
    states = torch.empty(2, 4, 16, dtype=torch.bfloat16)
    decoder.block_runners = StepRunners(visit, None, head, None, states)
    decoder.block_features = torch.empty(4, 2, 16, dtype=torch.bfloat16)
    target = DecoderTargetBlock(decoder, cache)

    def commit(features, positions, last=None):
        n = len(positions) if last is None else last.item() + 1
        taps[positions[:n]] = features[:n, 0]

    def commit_rows(features, offset):
        taps[offset : offset + len(features)] = features[:, 0]

    drafter = SimpleNamespace(
        config=SimpleNamespace(target_visits=(0,)), commit=commit, commit_rows=commit_rows
    )
    backend = SimpleNamespace(
        weights=weights,
        cache=cache,
        drafter=drafter,
        tokens_per_step=4,
        prefill_blocks=lambda part, start: target.prefill(part, start, drafter),
    )
    monkeypatch.setattr(prefill, "PARALLEL", ref.REFERENCE)
    monkeypatch.setattr(prefill, "MIN_PREFILL", 8 if parallel else 512)
    spans = []
    logits = prefill.prefill_prompt(backend, ids, 0, reserve=lambda a, b: spans.append((a, b)))
    assert spans == ([(0, 8), (8, 11)] if parallel else [(0, 11)])
    assert torch.equal(taps, expected)
    assert torch.equal(logits, expected[-1])
    taps[8:].zero_()
    retry = target.prefill(ids[8:], 8, drafter)
    assert torch.equal(retry, expected[-1])
    assert torch.equal(taps, expected)
