"""Qwen4 image prompts through the real tokenizer and a tiny CPU decoder."""

from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel import history, vision
from mega_decode.qwen4 import chat, prefill, ref, serve
from mega_decode.qwen4 import vision as qwen

from .image_support import data_url, gradient
from .test_qwen4_serve import server, tokenizer  # noqa: F401
from .test_qwen4_spec import CONFIG


def test_template_expands_images_in_place_without_caching_their_identity(tokenizer):  # noqa: F811
    endpoint = server(tokenizer)
    markers = [qwen.VISION_START_TOKEN_ID, qwen.IMAGE_TOKEN_ID, qwen.VISION_END_TOKEN_ID]
    a, b = (vision.Image(i, n, (3, 32, n * 32), None, None) for i, n in enumerate([3, 2]))

    def render(first, second, text="compare"):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": first},
                    {"type": "text", "text": text},
                    {"type": "image", "image": second},
                ],
            },
        ]
        return endpoint.prompt_ids({"messages": messages})

    template = server(tokenizer).prompt_ids(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<|vision_start|><|image_pad|><|vision_end|>compare"
                            "<|vision_start|><|image_pad|><|vision_end|>",
                        }
                    ],
                }
            ]
        }
    )
    for first, second in ((a, b), (b, a)):
        expected = template.copy()
        for image in (first, second):
            i = expected.index(markers[1])
            assert expected[i - 1 : i + 2] == markers
            expected[i : i + 1] = image.ids
        assert render(first, second) == expected
    with pytest.raises(ValueError, match="image"):
        render(a, b, "<|image_pad|>")


@pytest.fixture
def prompt(tmp_path, monkeypatch, seed_cpu):
    # Two six-token grids. Keep PLE, GDN and the full 32 rotary pairs in a tiny decoder.
    monkeypatch.setattr(qwen, "MIN_PIXELS", 1)
    monkeypatch.setattr(qwen, "IMAGE_TOKEN_ID", CONFIG.vocab_size - 1)
    config = replace(CONFIG, head_dim=64, index_head_dim=64, rotary_dim=64)
    images = qwen.Images(tmp_path, torch.device("cpu"))
    model = replace(ref.random_weights(config, device="cpu"), images=images)
    wide = images.open(data_url(gradient(64, 96)))
    tall = images.open(data_url(gradient(96, 64)))
    for image in (wide, tall):
        image.features = torch.randn(6, config.hidden_size).bfloat16()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield model, wide, tall
    finally:
        torch.set_num_threads(threads)


def oracle(model, wide, tall, cache):
    # Explicit HF-style positions of text, 2x3 image, text, 3x2 image and trailing text.
    positions = torch.tensor([
        [0, 0, 0], [1, 1, 1], [2, 2, 2],
        [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5],
        [6, 6, 6], [7, 7, 7],
        [8, 8, 8], [8, 8, 9], [8, 9, 8], [8, 9, 9], [8, 10, 8], [8, 10, 9],
        [11, 11, 11], [12, 12, 12], [13, 13, 13],
    ])  # fmt: skip
    c = model.config
    angles = positions[:, torch.arange(32) % 3] * ref.inverse_frequencies(
        c.rope_theta, 64, positions.device
    )
    angles = angles.repeat(1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    pads = [qwen.IMAGE_TOKEN_ID] * 6
    tokens = torch.tensor([10, 11, 12, *pads, 13, 14, *pads, 15, 16, 17])
    cache.tokens[:20] = tokens
    x = model.embed[tokens]
    x[3:9] = wide.features
    x[11:17] = tall.features
    h = x.repeat(1, c.hc_count)
    for layer in range(c.num_layers):
        h = ref.decoder_layer(
            model,
            layer,
            cache,
            h,
            torch.arange(20),
            0,
            cos,
            sin,
            ref.REFERENCE,
            group_rope=(cos[::4], sin[::4]),
        )
    return ref.project_logits(model, h)


@pytest.mark.parametrize("chunk", [1, 5, 18])
def test_image_prefill_handoff_and_text_continuation(prompt, chunk):
    model, wide, tall = prompt
    c = model.config
    expected = ref.Qwen4Cache.empty(c, 24, device="cpu")
    logits = oracle(model, wide, tall, expected)
    batch = ref.Qwen4Cache.empty(c, 24, device="cpu", sequences=2)
    slot = batch.slot(1)
    ids = [10, 11, 12, *wide.ids, 13, 14, *tall.ids, 15]
    tip = prefill.prefill_prompt(model, slot, ids, 0, kernels=ref.REFERENCE, chunk_size=chunk)
    assert not batch.slot(0).mrope.any()
    # The last group starts inside the image but only becomes visible after two decode steps.
    cache = ref.Qwen4Cache.empty(c, 20, device="cpu")
    history.transfer(
        serve.session_views(slot, None, len(ids)), serve.session_views(cache, None, len(ids))
    )
    next_rows = ref.forward_tokens(
        model, torch.tensor([16, 17]), torch.tensor([18]), cache, recurrent=True, all_logits=True
    )
    assert torch.equal(cache.tokens[:20], expected.tokens[:20])
    torch.testing.assert_close(cache.k[:, :, :20], expected.k[:, :, :20])
    torch.testing.assert_close(cache.index_groups[:, :5], expected.index_groups[:, :5])
    torch.testing.assert_close(torch.cat((tip[None], next_rows)), logits[17:])
    # A new text request reusing this slot must start at rotary position zero.
    text = [10, 11, 12, 13]
    prefill.prefill_prompt(model, slot, text, 0, kernels=ref.REFERENCE)
    prefill.prefill_prompt(replace(model, images=None), expected, text, 0, kernels=ref.REFERENCE)
    torch.testing.assert_close(slot.k[:, :, :4], expected.k[:, :, :4])


def test_image_rows_never_enter_short_prompt_replay(prompt, monkeypatch):
    model, wide, _ = prompt
    cache = ref.Qwen4Cache.empty(model.config, 24, device="cpu")
    backend = chat.StepPrefill(model, cache, width=2)
    backend.BATCH_PREFILL_MIN_TOKENS = 48
    monkeypatch.setattr(prefill, "KERNELS", ref.REFERENCE)
    backend.prefill([10, *wide.ids, 11], 0)
    assert cache.tokens[:8].tolist() == [10, *([qwen.IMAGE_TOKEN_ID] * 6), 11]
    with pytest.raises(ValueError, match="images"):
        prefill.prefill_prompt(
            replace(model, images=None), cache, list(wide.ids), 0, kernels=ref.REFERENCE
        )
