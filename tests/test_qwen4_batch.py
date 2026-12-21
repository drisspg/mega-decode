"""Replacing one decode slot must leave its neighbors on their own histories."""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dynamic import DynamicPool, dynamic_kv
from mega_decode.megakernel.history import Histories, RequestCache, transfer
from mega_decode.megakernel.paging import Region, current_pool
from mega_decode.megakernel.sampling import GREEDY, Sampling
from mega_decode.megakernel.scheduler import Scheduler
from mega_decode.qwen4 import chat, mtp, prefill, ref
from mega_decode.qwen4.batch import DecodeBatch
from mega_decode.qwen4.mtp_kernel import MTPMegakernel
from mega_decode.qwen4.serve import Qwen4Server, session_views

from .qwen4_tiny import assert_mtp_prefix_close, prefill_mtp_oracle
from .test_qwen4_spec import CONFIG, model  # noqa: F401
from .test_qwen4_spec_kernel import make_backends


def test_resume_swapped_slots_via_solo(model):  # noqa: F811
    cfg = replace(model.config, layer_types=(ref.INDEXED,), ple_layers=())
    h = cfg.hidden_size
    weights = mtp.MTPWeights(
        replace(model, config=cfg, layers=(model.layers[1],)),
        model.final_mixer.norm[:h], model.final_mixer.norm, model.embed[:h], model.lm_head[:h],
    )  # fmt: skip
    # Exercise real slot strides and CPU forwards without capturing a CUDA graph.
    target = ref.Qwen4Cache.empty(model.config, 64, device="cpu", sequences=2)
    draft = ref.Qwen4Cache.empty(cfg, 64, device="cpu", sequences=2)
    batch = DecodeBatch.__new__(DecodeBatch)
    batch.slots = [target.slot(i) for i in range(2)]
    contexts = [
        mtp.MTPDrafter(weights, c.tokens, 1, cache=draft.slot(i))
        for i, c in enumerate(batch.slots)
    ]
    batch.drafter = SimpleNamespace(contexts=contexts)
    solo = chat.Reference(model, ref.Qwen4Cache.empty(model.config, 96, device="cpu"))
    solo.prefill_context = mtp.MTPDrafter(weights, solo.cache.tokens, 2)
    server = Qwen4Server(SimpleNamespace(model=SimpleNamespace(backend=solo, tokenizer=None)))

    # Wrap both rings and discard a speculative pair across an indexer group boundary.
    prefixes = [torch.arange(35), torch.arange(43, 79)]
    for i, prefix in enumerate(prefixes):
        prefill_mtp_oracle(model, prefix, 0, batch.slots[i], contexts[i])
        prefill_mtp_oracle(model, torch.tensor([91, 92]), len(prefix), batch.slots[i], contexts[i])
    a, b = map(len, prefixes)
    histories = Histories(torch.device("cpu"))
    first = RequestCache(histories, server.session_tensors, batch, 0)
    second = RequestCache(histories, server.session_tensors, batch, 1)
    first.bind(None, None, a)
    second.bind(batch, 0, b)
    first.bind(batch, 1, a)

    def resume(
        cache: ref.Qwen4Cache, context: mtp.MTPDrafter, start: int
    ) -> tuple[torch.Tensor, ...]:
        logits = prefill.prefill_prompt(
            model, cache, [3], start, context.commit, kernels=ref.REFERENCE
        )
        feature = context.features[[start % ref.CONV_RING]]
        proposal, _ = mtp.forward_tokens(
            weights, feature, logits.argmax().view(1), start, context.cache
        )
        # Top-k can hide a missing raw key or an incorrect pending MTP pair.
        return logits, proposal, cache.index_k[:, :start], context.cache.index_k[:, :start]

    for i, prefix in enumerate(reversed(prefixes)):
        prefill_mtp_oracle(model, prefix, 0, solo.cache, solo.prefill_context)
        expected = resume(solo.cache, solo.prefill_context, len(prefix))
        actual = resume(batch.slots[i], contexts[i], len(prefix))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A wider target-only graph can consume the leading views without a draft cache.
    batch.drafter = None
    transfer(server.session_tensors(a + 1), batch.session_tensors(0, a + 1))
    assert torch.equal(batch.slots[0].tokens[: a + 1], solo.cache.tokens[: a + 1])
    next_id = torch.tensor([7])
    assert torch.equal(
        ref.forward_tokens(model, next_id, a + 1, batch.slots[0]),
        ref.forward_tokens(model, next_id, a + 1, solo.cache),
    )


def test_raw_index_pages_follow_solo_and_slot_prefixes():
    # Keep the real row selection but back the virtual allocations with CPU storage.
    pool = DynamicPool.__new__(DynamicPool)
    pool.device = torch.device("cpu")
    pool.size = 16 * CONFIG.index_head_dim * torch.bfloat16.itemsize
    pool.regions = {}

    def allocate(shape, axis, dtype):
        tensor = torch.zeros(shape, dtype=dtype)
        region = Region.__new__(Region)
        region.base = tensor.data_ptr()
        region.bind(tensor, axis)
        pool.regions[region.base] = region
        return tensor

    pool.allocate = allocate
    token = current_pool.set(pool)
    try:
        solo = ref.Qwen4Cache.empty(CONFIG, 96, device="cpu")
        batch = ref.Qwen4Cache.empty(CONFIG, 64, device="cpu", sequences=2)
    finally:
        current_pool.reset(token)
    for cache in (solo, batch.slot(1)):
        views = list(session_views(cache, None, 33))
        raw = next(view for view in views if view.data_ptr() == cache.index_k.data_ptr())
        assert pool.page_bytes(raw) == 3 * pool.size
        assert pool.page_bytes(cache.index_groups) is None


def test_target_only_promotion_returns_unused_mtp_pages(requires_cuda):
    device = current_device()
    config = replace(CONFIG, head_dim=256, index_head_dim=128)
    with dynamic_kv(device) as pool:
        n = pool.size // (2 * config.index_head_dim)
        target = ref.Qwen4Cache.empty(config, 4 * n, device=device, sequences=3)
        draft = ref.Qwen4Cache.empty(config, 4 * n, device=device, sequences=2)
        weights = SimpleNamespace(decoder=SimpleNamespace(config=config, embed=target.k))
        contexts = [
            mtp.MTPDrafter(weights, target.tokens[i], 1, cache=draft.slot(i)) for i in range(2)
        ]
        histories = Histories(device)
    wide, pair = (DecodeBatch.__new__(DecodeBatch) for _ in range(2))
    wide.slots = [target.slot(i) for i in range(3)]
    wide.drafter, wide.output = None, None
    pair.slots = wide.slots[:2]
    pair.output = torch.empty(2, 3)
    pair.drafter = SimpleNamespace(contexts=contexts)
    live = RequestCache(histories, None, pair, 1)
    initial = pool.mapped_bytes
    live.reserve(0, n + 1)
    # Each model grows by two pages each of K and V and one page of raw keys.
    assert pool.mapped_bytes == initial + 10 * pool.size
    pair.slots[1].k[:, :, n].fill_(3)
    pair.slots[1].index_k[:, n].fill_(7)
    contexts[1].cache.k[:, :, n].fill_(4)
    contexts[1].cache.index_k[:, n].fill_(8)
    live.bind(wide, 1, n + 1)
    assert pool.mapped_bytes == initial + 5 * pool.size
    assert (wide.slots[1].k[:, :, n] == 3).all()
    assert (wide.slots[1].index_k[:, n] == 7).all()
    assert not contexts[1].cache.k[:, :, n].count_nonzero()
    assert not contexts[1].cache.index_k[:, n].count_nonzero()
    # The idle pair still writes its predecessor.
    contexts[1].cache.k[:, :, -1].fill_(5)
    contexts[1].cache.index_k[:, -1].fill_(6)


@torch.no_grad()
def test_sibling_fork_restores_recurrent_and_draft_state(requires_qwen4_gpu, monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 8)
    (solo,) = make_backends(2, copies=1)
    batch = DecodeBatch(solo.weights, 2, 64, draft=solo.drafter)
    common = list(range(19))  # Neither a ring boundary nor a complete MTP index group.
    tail = [42, 43, 44]
    with closing(Scheduler(batch, set(), GREEDY)) as scheduler:
        for last in (31, 32):
            scheduler.submit(common + [last], 4, lambda *_: None).result(timeout=60)
        reply = scheduler.submit(common + tail, 1, lambda *_: None).result(timeout=60)
    assert reply.prompt_tokens == len(tail)

    # Replay the same prefill boundaries without the intervening sibling's decode.
    solo.batched_prefill(common[:8], 0)
    solo.batched_prefill(common[8:], 8)
    expected = solo.batched_prefill(tail, len(common))
    assert reply.tokens == [expected.argmax().item()]
    end = len(common) + len(tail)
    row = (end - 1) % solo.cache.state.shape[1]
    torch.testing.assert_close(
        batch.slots[0].state[:, row], solo.cache.state[:, row], rtol=0, atol=0
    )
    assert_mtp_prefix_close(batch.drafter.contexts[0], solo.prefill_context, end)


@torch.no_grad()
def test_resumed_chunk_ignores_interleaved_mtp_replay(requires_qwen4_gpu):
    (solo,) = make_backends(3, capacity=1088, copies=1)
    batch = DecodeBatch(solo.weights, 2, 1088, draft=solo.drafter)
    server = Qwen4Server(SimpleNamespace(model=SimpleNamespace(backend=solo, tokenizer=None)))
    prefix, chunk, tail = list(range(35)), list(range(1024)), [42, 43]
    start = len(prefix)
    end = start + len(chunk)
    solo.batched_prefill(prefix, 0)
    transfer(server.session_tensors(start), batch.session_tensors(1, start))
    solo.batched_prefill(chunk, start)
    batch.prefill(1, chunk, start)

    # While the other slot decodes, the paused slot feeds a real anchor and a guess.
    # Resume from the chunk tip, not from the speculative pair's updated position.
    batch.tokens[0] = batch.prefill(0, [7, 8]).argmax()
    batch.positions[0] = 2
    batch.tokens[1] = tail[0]
    batch.positions[1] = end
    batch.advance()
    expected = solo.batched_prefill(tail, end)
    actual = batch.prefill(1, tail, end)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert_mtp_prefix_close(batch.drafter.contexts[1], solo.prefill_context, end + len(tail))


@pytest.mark.parametrize("width", [2, 3, 4])
@torch.no_grad()
def test_replace_slot_during_replay(requires_qwen4_gpu, width):
    device = current_device()
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device=device)
    batch = DecodeBatch(weights, width, 64)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(4)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.epochs.remaining = 0
    batch.advance(2)

    # Match the reduction order: slot zero starts fresh, the others run uninterrupted.
    fresh = DecodeBatch(weights, width, 64)
    fresh.tokens.copy_(seeds)
    fresh.tokens[0] = 42
    for slots, steps in [(range(1), 2), (range(1, width), 4)]:
        fresh.advance(steps)
        for i in slots:
            assert torch.equal(batch.positions[i], fresh.positions[i])
            assert torch.equal(batch.tokens[i], fresh.tokens[i])
            assert torch.equal(batch.features[i], fresh.features[i])


@pytest.mark.parametrize("sampling, promote_spec", [(GREEDY, False), (Sampling(0.6, 1), True)])
@torch.no_grad()
def test_paired_mtp_unequal_rewinds_and_replacement(requires_qwen4_gpu, sampling, promote_spec):
    (solo,) = make_backends(2, copies=1)
    weights, draft = solo.weights, solo.drafter.context.weights
    # The only draft id is the first sequence's next greedy token. This forces
    # acceptance in one slot and rejection in the other, without patching the graph.
    prompts = [list(range(3, 34)), [37, 52, 64]]
    ids = torch.tensor([7, 8], device=weights.embed.device)
    expected = []
    for i, prompt in enumerate(prompts):
        solo.batched_prefill(prompt, 0)
        scores, _ = solo.target(ids, ids.new_tensor([len(prompt)]))
        expected.append(int(scores[0].argmax()))
    assert expected[0] != expected[1]
    short = MTPMegakernel(draft, solo.cache.tokens, 1, draft_token_ids=(expected[0],))
    wide = DecodeBatch(weights, 4, 64, sampling=sampling, draft=short if promote_spec else None)
    batch = DecodeBatch(weights, 2, 64, sampling=sampling, draft=short, wider=wide)
    for i, prompt in enumerate(prompts):
        batch.prefill(i, prompt)
        batch.positions[i] = len(prompt)
    batch.tokens.fill_(7)
    batch.advance()
    replies = batch.readout()
    assert [len(r) for r in replies] == [2, 1]
    assert [r[0] for r in replies] == expected
    assert batch.positions.tolist() == [33, 4]
    assert batch.tokens.tolist() == [r[-1] for r in replies]

    # Refill only the second slot. Rebuild the first sequence independently and
    # compare its next committed tokens to the uninterrupted captured graph.
    batch.prefill(1, [99, 33, 27, 15])
    batch.positions[1] = 4
    batch.tokens[1] = 42
    batch.epochs.remaining = batch.drafter.epochs.remaining = 0
    batch.advance()
    solo.batched_prefill(prompts[0], 0)
    block = ids.new_tensor([7, expected[0]])
    solo.target(block, ids.new_tensor([31]))
    block[0] = replies[0][-1]
    scores, _ = solo.target(block, ids.new_tensor([33]))
    got = batch.readout()[0]
    assert got == scores.argmax(-1).tolist()[: len(got)]

    # A third arrival promotes the batch without copying or replaying live history.
    before = batch.positions.tolist()
    block[0] = got[-1]
    expected, _ = solo.target(block, ids.new_tensor([before[0]]))
    wide.prefill(2, [13, 11, 19, 103])
    wide.positions[2] = 4
    wide.tokens[2] = 5
    wide.advance()
    emitted = wide.readout()
    assert wide.positions.tolist() == [
        a + len(b) for a, b in zip([*before, 4, 0], emitted, strict=True)
    ]
    assert emitted[0][0] == expected[0].argmax()
    if not promote_spec:
        assert wide.positions.tolist() == [before[0] + 1, before[1] + 1, 5, 1]


@torch.no_grad()
def test_paired_mtp_draft_state_matches_isolated_histories(requires_qwen4_gpu, monkeypatch):
    first, second, third, fourth, replacement = make_backends(
        2, copies=5, draft_token_ids=(51, 17, 43, 9, 35)
    )
    sampling = Sampling(1.0)
    device = first.weights.embed.device
    # The small shortlist makes each proposal much more likely under q than p.
    # Control only the acceptance uniforms: keep the first draft, reject the second.
    draws = torch.tensor([0.0, 0.99, 0.99, 0.0], device=device).view(4, 1, 1)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "rand_like", lambda x: draws[: len(x)])
        wide = DecodeBatch(first.weights, 4, 64, sampling=sampling, draft=first.drafter)
        batch = DecodeBatch(
            first.weights, 2, 64, sampling=sampling, draft=first.drafter, wider=wide
        )

    def feed(i: int, solo: chat.MegakernelSpec, prompt: list[int]) -> None:
        solo.batched_prefill(prompt, 0)
        batch.tokens[i] = batch.prefill(i, prompt).argmax()
        batch.positions[i] = len(prompt)

    def check_step(*histories: chat.MegakernelSpec) -> None:
        starts = batch.positions.tolist()
        anchors = batch.tokens.tolist()
        batch.advance()
        replies = batch.readout()
        assert [len(row) for row in replies] == [2, 1, 1, 2][: len(histories)]
        expected = []
        for i, solo in enumerate(histories):
            # Re-prefilling generated tokens changes rounding. Teacher-force the same
            # decode blocks, but commit only real rows (the second input can be padding).
            reply = replies[i]
            block = batch.tokens.new_tensor([anchors[i], reply[0]])
            pos = block.new_tensor([starts[i]])
            _, features = solo.target(block, pos)
            count = len(reply)
            oracle = solo.drafter.context
            oracle.commit(features[:count], pos + solo.target.offsets[:count])
            assert_mtp_prefix_close(batch.drafter.contexts[i], oracle, starts[i] + count)
            _, q = solo.drafter.sample(block.new_tensor([reply[-1]]), pos + count, sampling)
            expected.append(q)
        _, actual = batch.drafter.propose(batch.tokens, batch.positions, sampling)
        # The batched projections and solo GEMV round differently. Allow two BF16
        # epsilons of relative probability error, keeping off-shortlist mass exactly zero.
        torch.testing.assert_close(
            actual, torch.stack(expected), atol=0, rtol=2 * torch.finfo(torch.bfloat16).eps
        )

    with torch.random.fork_rng(devices=[device]):
        torch.cuda.manual_seed(17)
        feed(0, first, list(range(7)))
        feed(1, second, [37, 52, 64])
        check_step(first, second)  # The first slot completes a group of four MTP pairs.
        batch = wide  # Both draft histories must survive promotion, including partial groups.
        feed(2, third, [11, 21, 31, 41, 51])
        feed(3, fourth, [17, 19])
        check_step(first, second, third, fourth)
        feed(1, replacement, [99, 33, 27, 15])
        check_step(first, replacement, third, fourth)
