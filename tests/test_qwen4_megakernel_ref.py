"""Qwen4's torch text oracle versus Transformers' eager decoder on a random bf16 model."""

from dataclasses import asdict

import pytest
import torch

from mega_decode.qwen4 import prefill
from mega_decode.qwen4.ref import (
    CONV_RING,
    Qwen4Cache,
    forward_tokens,
    load_qwen4_weights,
)

from .qwen4_tiny import compare_logits, fp32_copy, save_tiny_checkpoint, tiny_models


@pytest.fixture(scope="module")
def models(requires_sm100):
    with pytest.MonkeyPatch.context() as patch:
        yield tiny_models(patch)


@torch.no_grad()
@pytest.mark.parametrize(
    "prompt_len,decode_steps,second_turn",
    [(24, CONV_RING + 4, 0), (24, 3, 11), (2, 3, 5), (70, 2, 5)],
    # Short prompts and turns pad HF's convolution states; 70 tokens carry the chunked rule's
    # state across chunks.
    ids=["wrap_rings", "second_turn", "short_turns", "two_chunks"],
)
def test_prefill_and_decode_match_hf_bitwise(models, prompt_len, decode_steps, second_turn):
    hf, weights = models
    cache = Qwen4Cache.empty(weights.config, max_len=128, device="cuda")
    generator = torch.Generator().manual_seed(1)
    prompt = torch.randint(2, hf.config.vocab_size, (prompt_len,), generator=generator)
    prompt[[5, 21] if prompt_len > 21 else []] = hf.config.eos_token_id  # Reset PLE history.
    prompt = prompt.cuda()
    expected = hf(prompt[None], use_cache=True)
    logits = forward_tokens(weights, prompt, 0, cache, all_logits=True)
    torch.testing.assert_close(logits, expected.logits[0].float(), atol=0, rtol=0)

    pos = prompt.numel()
    for _ in range(decode_steps):
        token = expected.logits[0, -1].argmax().reshape(1)
        expected = hf(token[None], cache=expected.cache, use_cache=True)
        logits = forward_tokens(weights, token, pos, cache)
        torch.testing.assert_close(
            logits,
            expected.logits[0, -1].float(),
            atol=0,
            rtol=0,
            msg=lambda m, p=pos: f"pos={p}: {m}",
        )
        pos += 1

    if second_turn:
        # Start mid-compression-group, with live GDN and dilated PLE histories from turn one.
        continuation = torch.randint(2, hf.config.vocab_size, (second_turn,), generator=generator)
        continuation[1] = hf.config.eos_token_id
        continuation = continuation.cuda()
        expected = hf(continuation[None], cache=expected.cache, use_cache=True)
        logits = forward_tokens(weights, continuation, pos, cache, all_logits=True)
        torch.testing.assert_close(logits, expected.logits[0].float(), atol=0, rtol=0)


@torch.no_grad()
def test_batched_prefill_matches_hf_at_bf16_precision(models, monkeypatch):
    hf, weights = models
    cache = Qwen4Cache.empty(weights.config, max_len=128, device="cuda")
    high = fp32_copy(cache)
    tokens = torch.randint(
        2, hf.config.vocab_size, (70,), generator=torch.Generator().manual_seed(7)
    ).cuda()
    monkeypatch.setattr(prefill, "CHUNK", 33)
    logits = prefill.prefill_prompt(weights, cache, tokens.tolist(), 0)
    eager = hf(tokens[None], use_cache=True).logits[0, -1].float()
    precise = forward_tokens(fp32_copy(weights), tokens, 0, high)
    metrics = compare_logits(logits, eager, precise)
    assert metrics["passed"], metrics


def test_checkpoint_loader_matches_hf_weights(models, tmp_path):
    hf, weights = models
    loaded = load_qwen4_weights(save_tiny_checkpoint(hf, tmp_path), device="cuda")
    actual, expected = asdict(loaded), asdict(weights)
    assert actual.pop("config") == expected.pop("config")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
