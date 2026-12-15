"""Staged, fused-half and visit decode from an oracle prefill through ring wrap and rollback."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.chat import SYNC_EVERY, Chat, Sampling
from mega_decode.qwen4 import chat, fast, ref
from mega_decode.qwen4.runner import Qwen4Megakernel

from .qwen4_tiny import compare_logits, fp32_copy

pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu")


@torch.no_grad()
@pytest.mark.parametrize(
    ("layer_mode", "kernel_stages"),
    [
        (None, None),
        ("staged", None),
        (None, frozenset()),
        ("halves", None),
        ("visit", None),
        (("attention", "mlp", "visit", "staged"), None),
    ],
    ids=["default", "staged", "torch-stages", "halves", "visit", "mixed-layers"],
)
def test_step_matches_greedy_and_rewinds(layer_mode, kernel_stages, record_compiles):
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device="cuda")
    if torch.cuda.get_device_capability() == (12, 1) and (
        layer_mode not in (None, "halves") or kernel_stages is not None
    ):
        pytest.skip("only fused halves run on GB10")
    baseline, eager, graphed = (ref.Qwen4Cache.empty(config, 64, device="cuda") for _ in range(3))
    decoder, replay_decoder = (
        Qwen4Megakernel(weights, cache, layer_mode=layer_mode, kernel_stages=kernel_stages)
        for cache in (eager, graphed)
    )
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    graph_pos, graph_token = pos.clone(), token.clone()

    weights_fp32 = fp32_copy(weights)

    def check_step_logits(actual: torch.Tensor) -> torch.Tensor:
        # Start both oracles on the same history; only the BF16 oracle advances the baseline.
        # Max and RMS errors against FP32 must each be within 2x eager BF16's + roundoff.
        high = ref.forward_tokens(weights_fp32, token, pos, fp32_copy(baseline))
        expected = ref.forward_tokens(weights, token, pos, baseline)
        metrics = compare_logits(actual, expected, high)
        assert metrics["passed"], metrics
        return expected

    declared = set(decoder.kernels())
    modules = {sys.modules[type(stage).__module__] for stage in decoder.stage_runners}
    modules.update(sys.modules[fn.__module__] for fn, *_ in declared)
    calls = record_compiles(*modules)
    first_logits = decoder.step(token, pos)
    assert calls == declared
    assert first_logits.argmax() == check_step_logits(first_logits).argmax()

    def graph_step():
        scores = replay_decoder.step(graph_token, graph_pos)
        graph_token.copy_(scores.argmax())
        graph_pos.add_(1)

    graph = capture(graph_step, reps=1, device=graph_pos.device)
    prompt = torch.tensor([2, 17, 8, 51, 13], device="cuda")
    for cache in (baseline, eager, graphed):
        first = ref.forward_tokens(weights, prompt, 0, cache)
    token.copy_(first.argmax())
    graph_token.copy_(token)
    graph_pos.fill_(prompt.numel())
    rewind = ref.CONV_RING + 1  # inside an index group, across both ring wraps
    original = []
    for step in range(prompt.numel(), rewind + SYNC_EVERY):
        pos.fill_(step)
        logits = decoder.step(token, pos)
        expected = (
            check_step_logits(logits)
            if step == prompt.numel()
            else fast.decode_step(weights, token, pos, baseline)
        )
        graph.graph.replay()
        torch.testing.assert_close(replay_decoder.logits, logits, atol=0, rtol=0)
        if step == rewind:
            rewind_token = token.clone()
        if step >= rewind:
            original.append(logits.clone())
        # BF16 may tie exactly on GB10. Follow the graph's choice among oracle maxima.
        token.copy_(graph_token)
        assert expected.flatten()[token.item()] == expected.max(), (
            f"position {step}: expected {expected.argmax().item()}, got {graph_token.item()}; "
            f"oracle top two: {expected.topk(2)}; max logit error: {(logits - expected).abs().max()}"
        )

    # Overwrite eight discarded positions with a different branch. Its future cache rows
    # must not affect the original branch when the chat rewinds inside a group.
    graph_pos.fill_(rewind)
    graph_token.copy_((rewind_token + 1) % config.vocab_size)
    for _ in original:
        graph.graph.replay()
    graph_pos.fill_(rewind)
    graph_token.copy_(rewind_token)
    for scores in original:
        graph.graph.replay()
        torch.testing.assert_close(replay_decoder.logits, scores, atol=0, rtol=0)


@torch.no_grad()
def test_plain_chat_decodes_through_a_generation_reset():
    cfg = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=())
    backend = chat.Megakernel(
        ref.random_weights(cfg, device="cuda"), ref.Qwen4Cache.empty(cfg, 64, device="cuda")
    )
    model = SimpleNamespace(
        max_len=64,
        backend=backend,
        prefill=backend.prefill,
        stops=set(),
        device=backend.cache.k.device,
    )
    conversation = Chat(model)

    def decode():
        return conversation.generate(
            [2, 17, 8], 3 * SYNC_EVERY, Sampling(), lambda *_: None
        ).tokens

    expected = decode()
    expected_logits = backend.runner.logits.clone()
    epochs = backend.runner.epochs
    before = epochs.generations[0].item()
    conversation.restart()
    # Keep the live graphs and their buffers; only shorten the host reservation budget.
    epochs.capacity = epochs.remaining = 2 * SYNC_EVERY
    assert decode() == expected
    torch.testing.assert_close(backend.runner.logits, expected_logits, atol=0, rtol=0)
    assert 0 < epochs.generations[0].item() < before, "decode must cross a real bank reset"


@torch.no_grad()
def test_cache_capacity_changes_neither_logits_nor_compiles():
    """The default schedule on a 524288-token cache decodes the bits of a cache that ends at
    the stepped positions, with the same compiled kernels: capacity only sizes the indexed
    half's row table (past 32768 groups, another front and a deeper merge tree) and scratch."""
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device="cuda")
    used = 8200  # 2050 groups: both sides of the 2048 that one CTA selects from
    rng = torch.Generator(device="cuda").manual_seed(3)
    small, large = (
        ref.Qwen4Cache.empty(config, used, device="cuda"),
        ref.Qwen4Cache.empty(config, 524288, device="cuda"),
    )
    small.tokens.random_(config.vocab_size, generator=rng)
    large.tokens[:used] = small.tokens
    for name in ("conv", "state", "ple_conv"):
        getattr(large, name).copy_(getattr(small, name).normal_(generator=rng))
    by_position = ("k", "v", "index_k", "index_groups")  # (..., positions or groups, dim)
    for name in by_position:
        history, longer = getattr(small, name).normal_(generator=rng), getattr(large, name)
        longer.fill_(float("nan"))  # rows past the shorter cache must never be read
        longer[..., : history.shape[-2], :] = history

    token = torch.zeros(1, device="cuda", dtype=torch.int64)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    logits, kernels, compiled = [], [], []
    for cache in (small, large):
        decoder = Qwen4Megakernel(weights, cache)
        steps = []
        # Dense, 513 groups, 2048 groups, then a merge of 2049 and (at the last row) 2050.
        for step in (1, 2051, 8191, 8195, 8196, used - 1):
            pos.fill_(step)
            token.fill_(step % config.vocab_size)
            steps.append(decoder.step(token, pos).clone())
        logits.append(torch.stack(steps))
        kernels.append(decoder.kernels())
        compiled.append([fn.cache_info() for fn, *_ in kernels[-1]])
    assert kernels[0] == kernels[1]
    for shorter, longer in zip(*compiled):  # the longer cache's launches hit, none compiled
        assert longer.currsize == shorter.currsize and longer.hits > shorter.hits
    torch.testing.assert_close(logits[1], logits[0], rtol=0, atol=0)
    for name in by_position:
        history, longer = getattr(small, name), getattr(large, name)
        rows = history.shape[-2]
        torch.testing.assert_close(longer[..., :rows, :], history, rtol=0, atol=0)
        assert longer[..., rows:, :].isnan().all()


@torch.no_grad()
def test_plain_step_consumes_batched_prefill_at_a_cached_prefix(monkeypatch):
    monkeypatch.setattr(chat.Megakernel, "BATCH_PREFILL_MIN_TOKENS", 0)
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device="cuda")
    cache, eager = (ref.Qwen4Cache.empty(config, 64, device="cuda") for _ in range(2))
    backend = chat.Megakernel(weights, cache)
    start = 0
    for ids in ([2, 17, 8, 51, 13], [7, 1, 30]):
        logits = backend.prefill(ids, start)
        expected = ref.forward_tokens(weights, torch.tensor(ids, device="cuda"), start, eager)
        start += len(ids)
        # Decode consumes the continuous GDN/conv and indexed-cache history from both routes.
        token = expected.argmax().reshape(1)
        assert logits.argmax() == token
        pos = torch.tensor([start], dtype=torch.int32, device="cuda")
        actual = backend.step(token, pos)
        expected = ref.forward_tokens(weights, token, start, eager)
        atol = 4 * torch.finfo(torch.bfloat16).eps * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
        start += 1


@torch.no_grad()
def test_plain_short_prompt_matches_decode_steps_across_the_batch_threshold(monkeypatch):
    monkeypatch.setattr(chat.Megakernel, "BATCH_PREFILL_MIN_TOKENS", 5)
    cfg = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(cfg, device="cuda")
    live, control = (
        chat.Megakernel(weights, ref.Qwen4Cache.empty(cfg, 64, device="cuda")) for _ in range(2)
    )
    start = 0
    for ids, bad_start in (([], 0), ([2], -1), ([2, 3], 63)):
        with pytest.raises(ValueError, match="out-of-bounds prefill"):
            live.prefill(ids, bad_start)
    saved = []
    for ids in ([2, 17, 8], [51, 13, 7, 1, 30], [19, 6]):
        actual = live.prefill(ids, start)
        if len(ids) == 5:
            expected = control.batched_prefill(ids, start)
        else:
            control.reserve_steps(len(ids))
            for i, token in enumerate(ids):
                expected = control.step(
                    torch.tensor([token], device="cuda"),
                    torch.tensor([start + i], device="cuda", dtype=torch.int32),
                )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(vars(live.cache), vars(control.cache), atol=0, rtol=0)
        saved.append((actual, expected.clone()))
        start += len(ids)
    for actual, expected in saved:  # Later replays must not overwrite returned logits.
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
