"""Qwen4 MTP half composition and proposal replay across acceptance and rewind."""

from dataclasses import replace

import pytest
import torch
import triton

from mega_decode.megakernel.sampling import Sampling
from mega_decode.qwen4 import (
    fp8_experts,
    geometry,
    head_kernel,
    indexed_half,
    mixer_kernel,
    mlp_half,
    mtp,
    ref,
)
from mega_decode.qwen4.mtp_kernel import (
    ARGMAX_TILE,
    MTPInputs,
    MTPMegakernel,
    draft_argmax,
)

from .qwen4_tiny import compare_logits, fp8_layer, fp32_copy

pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu", "fp32_bf16_matmul_reductions")


@pytest.fixture(scope="module")
def draft(requires_qwen4_gpu):
    config = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=(), vocab_size=64
    )
    w = ref.random_weights(config, seed=51, device="cuda")
    h = config.hidden_size
    rng = torch.Generator(device=w.embed.device).manual_seed(23)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=w.embed.device)

    return mtp.MTPWeights(
        w,
        (0.1 * rand(h)).bfloat16(),
        (0.1 * rand(config.hc_size)).bfloat16(),
        (rand(h, h) / h**0.5).bfloat16(),
        (rand(h, h) / h**0.5).bfloat16(),
    )


def target_history(weights, capacity):
    config = weights.decoder.config
    device = weights.decoder.embed.device
    rng = torch.Generator(device=device).manual_seed(9)
    ids = torch.randint(config.vocab_size, (capacity,), generator=rng, device=device)
    hidden = torch.randn(capacity, config.hc_size, generator=rng, device=device).bfloat16()
    return ids, hidden, torch.arange(capacity, device=device)


def test_mtp_rejects_strided_target_history(draft):
    ids = torch.arange(8, device=draft.decoder.embed.device)[::2]
    with pytest.raises(ValueError, match="target_tokens"):
        MTPMegakernel(draft, ids, 1)


@torch.no_grad()
def test_input_fusion_preserves_eager_bf16_rounding_on_strided_features(draft):
    c = draft.decoder.config
    device = draft.decoder.embed.device
    rng = torch.Generator(device=device).manual_seed(422)
    inputs = MTPInputs(draft)
    rows = torch.randn((3, c.hc_size, 2), dtype=torch.bfloat16, device=device, generator=rng)
    for x, token in zip(rows[:, :, 1], torch.tensor([0, 9, 17], device=device).split(1)):
        x = x.view(1, c.hc_size)
        torch.testing.assert_close(
            inputs(x, token), mtp.fuse_inputs(draft, x, token), rtol=0, atol=0
        )


@torch.no_grad()
def test_draft_argmax_ties_and_partial_tiles_reuse_kernels(triton_compiles):
    out = torch.empty(1, dtype=torch.long, device="cuda")
    for n in (1, 16, 19, 1024, 1025, 1040, 2081, 32768):
        scores = torch.empty(n, device="cuda")
        indices = torch.arange(n, device="cuda") * 2 + 3
        winners = out.new_empty(triton.cdiv(n, ARGMAX_TILE))
        for v in (-torch.inf, 0.0, torch.inf, torch.nan):
            scores.fill_(-torch.inf)
            scores[n // 3] = -0.0 if v == 0.0 else v
            scores[-1] = v
            for ids in (None, indices):
                draft_argmax(scores, ids, winners, out)
                i = scores.argmax().view(1)
                torch.testing.assert_close(out, i if ids is None else ids[i], rtol=0, atol=0)
    # A tile or an indirect reduction, with or without an ID map. Sizes within each
    # case don't compile new code (including the partial-tile bounds check).
    assert triton_compiles["_draft_argmax"] == 4


@torch.no_grad()
@pytest.mark.parametrize("compact_fp8", [False, True])
def test_mtp_step_logits_and_recursive_state_against_oracle(draft, record_compiles, compact_fp8):
    oracle, kernels = draft, ref.REFERENCE
    if compact_fp8:
        if not geometry.streams_fp8(draft.decoder.embed.device):
            pytest.skip("only datacenter Blackwell keeps the draft layer packed")
        layer = fp8_layer(draft.decoder.layers[0])
        draft = replace(draft, decoder=replace(draft.decoder, layers=(layer,)))
        # Model SM100's W8A8 draft experts, including in the FP32 control.
        oracle, kernels = draft, fp8_experts.KERNELS
    ids, features, positions = target_history(draft, 48)
    decoder = MTPMegakernel(draft, ids, 1)
    declared = set(decoder.kernels())
    calls = record_compiles(indexed_half, mlp_half, mixer_kernel, head_kernel)
    now = 7  # MTP row completes a QSA group; the anchor is the successor at now+1.
    decoder.context.commit(features[: now + 1], positions[: now + 1])
    cache = decoder.context.cache
    oracle_cache, high_cache = (
        replace(cache, **{k: v.clone() for k, v in vars(cache).items()}),
        fp32_copy(cache),
    )
    hidden, token = features[now : now + 1], ids[now + 1 : now + 2]
    actual = decoder.draft_step(hidden, token, positions[now : now + 1].int())
    low = mtp.forward_tokens(oracle, hidden, token, now, oracle_cache, kernels=kernels)
    high = mtp.forward_tokens(
        fp32_copy(oracle), hidden.float(), token, now, high_cache, kernels=kernels
    )
    assert calls == declared
    for got, expected, reference in zip(actual, low, high):
        metrics = compare_logits(got.flatten(), expected.flatten(), reference.flatten())
        assert metrics["passed"], metrics


@torch.no_grad()
@pytest.mark.parametrize("allowed", [None, [51, 17, 43, 9, 35]])
@pytest.mark.parametrize(
    "sampling", [Sampling(0.7), Sampling(0.7, top_k=2)], ids=["plain", "top-k"]
)
def test_sample_replays_conditional_full_vocab_probabilities(draft, allowed, sampling):
    ids, features, positions = target_history(draft, 48)
    decoder = MTPMegakernel(draft, ids, 2, draft_token_ids=allowed)
    decoder.context.commit(features[:12], positions[:12])
    anchor, pos = ids[12:13].clone(), positions[12:13].clone()
    decoder.sample(anchor, pos, sampling)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, q = decoder.sample(anchor, pos, sampling)
    for start in (12, 11):
        anchor.copy_(ids[start : start + 1])
        pos.fill_(start)
        with torch.random.fork_rng(devices=[anchor.device]):
            torch.cuda.manual_seed(start)
            graph.replay()
        rng = torch.Generator(device=anchor.device).manual_seed(start)
        hidden, token = features[start - 1 : start], anchor
        for i in range(2):
            scores, hidden = decoder.draft_step(hidden, token, (pos - 1 + i).int())
            if sampling.top_k:
                kth = scores.topk(sampling.top_k).values[-1]
                scores = scores.masked_fill(scores < kth, -torch.inf)
            expected = (scores / sampling.temperature).softmax(0)
            token = tokens[i : i + 1]
            if not sampling.top_k:
                # Preserve temperature-only draws, including the compact shortlist's RNG shape.
                noise = torch.empty_like(scores, dtype=torch.float64).exponential_(generator=rng)
                index = (expected / noise).argmax().item()
                assert token.item() == (index if allowed is None else sorted(allowed)[index])
            if allowed is not None:
                dense = scores.new_zeros((draft.decoder.config.vocab_size,))
                dense[sorted(allowed)] = expected
                expected = dense
            torch.testing.assert_close(q[i], expected)
            assert q[i, token] > 0


@torch.no_grad()
@pytest.mark.parametrize("tie", [False, True], ids=["recursive", "tied-logits"])
def test_draft_vocabulary_replays_restricted_full_head_argmax(draft, tie):
    allowed = [51, 17, 43, 9, 35]  # Noncontiguous, unsorted, and a partial 32-row head tile.
    if tie:
        head = draft.decoder.lm_head.clone()
        head[allowed] = head[allowed[0]].clone()
        draft = replace(draft, decoder=replace(draft.decoder, lm_head=head))
    ids, features, positions = target_history(draft, 48)
    full = MTPMegakernel(draft, ids, 2)
    restricted = MTPMegakernel(draft, ids, 2, draft_token_ids=allowed)
    start = 12
    for decoder in (full, restricted):
        decoder.context.commit(features[:start], positions[:start])
    anchor, pos = ids[start : start + 1], positions[start : start + 1]
    restricted.propose(anchor, pos)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        drafts = restricted.propose(anchor, pos)
    drafts.fill_(-1)
    graph.replay()
    hidden, token = features[start - 1 : start], anchor
    expected = []
    for i in range(2):
        scores, hidden = full.draft_step(hidden, token, (pos - 1 + i).int())
        # A dense mask retains the full vocabulary's lowest-ID tie rule.
        mask = torch.full_like(scores, -torch.inf)
        mask[allowed] = scores[allowed]
        token = mask.argmax().reshape(1)
        expected.append(token)
    torch.testing.assert_close(drafts, torch.cat(expected), rtol=0, atol=0)
    if tie:
        assert drafts.tolist() == [min(allowed)] * 2


@torch.no_grad()
@pytest.mark.parametrize("num_drafts", [1, 3], ids=["k2", "k4"])
def test_mtp_proposals_replay_after_partial_accept_and_chat_rewind(draft, num_drafts):
    # The prompt wrapped the target feature ring; cache slots are absolute.
    capacity, start = 48, 34
    ids, features, positions = target_history(draft, capacity)
    decoder = MTPMegakernel(draft, ids, num_drafts)
    decoder.context.commit(features[:start], positions[:start])
    pos, anchor = positions[start : start + 1].clone(), ids[start : start + 1].clone()
    decoder.propose(anchor, pos)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = decoder.propose(anchor, pos)

    def check(now):
        # A clean head teacher-forces the actual prefix from scratch, never the future guesses.
        oracle = mtp.MTPDrafter(draft, ids, num_drafts)
        oracle.commit(features[:now], positions[:now])
        anchor.copy_(ids[now : now + 1])
        pos.fill_(now)
        expected = oracle.propose(anchor, pos)
        eager = decoder.propose(anchor, pos).clone()
        replayed.fill_(-1)
        graph.replay()
        torch.testing.assert_close(replayed, eager, atol=0, rtol=0)
        torch.testing.assert_close(replayed, expected, atol=0, rtol=0)

    check(start)
    # Reject all drafts at k=2, and all but the first at k=4: the committed feature is
    # not the last row written. The uncommitted suffix left provisional KV behind.
    accepted = num_drafts // 2
    rows = slice(start, start + num_drafts + 1)
    decoder.commit(features[rows], positions[rows], last=pos.new_tensor(accepted))
    check(start + accepted + 1)
    # The next turn cuts off a chat replay earlier than the previous cursor. Feed different
    # known tokens/features there, then compare again without recapturing or clearing caches.
    rows = slice(start - 3, start + 1)
    features[rows].neg_()
    ids[rows] = (ids[rows] + 7) % draft.decoder.config.vocab_size
    decoder.context.commit(features[rows], positions[rows])
    check(start + 1)
