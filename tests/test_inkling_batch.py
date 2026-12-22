"""A replacement gets fresh history while the other Inkling slots continue uninterrupted."""

import functools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.inkling import dspark, prefill, quant, ref, serve
from mega_decode.inkling.batch import DecodeBatch
from mega_decode.inkling.draft import DSparkMegakernel
from mega_decode.inkling.megakernel import InklingDecoder, InklingVisitMegakernel
from mega_decode.inkling.prefill_attention import flex_attend
from mega_decode.inkling.spec import DecoderTargetBlock
from mega_decode.megakernel.chat import SYNC_EVERY, SpecBackend
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dynamic import dynamic_kv
from mega_decode.megakernel.formats import NVFP4
from mega_decode.megakernel.history import Histories, RequestCache, transfer
from mega_decode.megakernel.sampling import GREEDY, Sampling

from .test_inkling_megakernel_visit import (
    assert_caches_equal,
    clone,
    random_core_layer,
    restore,
    with_quantized_experts,
)


def random_weights(
    device: torch.device, top_k: int = 2, full_layers: tuple[int, ...] = ()
) -> ref.InklingWeights:
    config = ref.InklingConfig(
        hidden_size=768, num_q_heads=8, num_kv_heads=4, rel_extent=64, sliding_window=64,
        num_experts=32, experts_per_token=top_k, moe_intermediate_size=192, vocab_size=127,
        num_layers=3, full_layers=full_layers, block_layers=1, loop_start=1, loop_end=3, num_passes=2,
        fp32_lm_head=True,
    )  # fmt: skip
    h = config.hidden_size
    gen = torch.Generator(device=device).manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, generator=gen)

    return ref.InklingWeights(
        embed=randn(config.vocab_size, h).bfloat16(),
        embed_norm=torch.ones(h, device=device, dtype=torch.bfloat16),
        final_norm=torch.ones(h, device=device, dtype=torch.bfloat16),
        final_query=randn(h),
        lm_head=(randn(config.vocab_size, h) * h**-0.5).bfloat16(),
        message_queries=randn(config.loop_layers, 4, h),
        layers=tuple(
            random_core_layer(config, i, seed=i, device=device) for i in range(config.num_layers)
        ),
        config=config,
    )


def test_prefill_views_write_packed_visit_rows():
    config = ref.InklingConfig(num_layers=2, num_passes=1)
    packed = ref.InklingCache.empty(config, 64, device="cpu", sequences=3)
    for index, slot in enumerate(packed.slots()):
        for tensor in vars(slot).values():
            tensor[1].fill_(index + 1)
    for tensor in vars(packed).values():
        assert not tensor[0].any()
        expected = torch.arange(1, 4).view(3, 1)
        assert (tensor[1].view(3, -1) == expected).all()


@pytest.mark.parametrize("speculative", [False, True])
def test_restore_solo_prefix_into_packed_slot(speculative):
    config = ref.InklingConfig(num_layers=2, num_passes=1, num_kv_heads=2, hidden_size=32)
    dc = dspark.DSparkConfig(num_layers=1, num_kv_heads=1)
    solo = ref.InklingCache.empty(config, 128, device="cpu")
    draft = dspark.DSparkCache.empty(dc, 192, device="cpu")
    backend = SpecBackend(SimpleNamespace(tokens=2), SimpleNamespace(cache=draft, num_drafts=1))
    model = SimpleNamespace(cache=solo, backend=backend, tokenizer=None)
    server = serve.Server(SimpleNamespace(model=model), GREEDY)
    for i, tensor in enumerate((*vars(solo).values(), draft.k, draft.v), 1):
        tensor.fill_(i)

    batch = DecodeBatch.__new__(DecodeBatch)
    batch.slots = ref.InklingCache.empty(config, 64, device="cpu", sequences=2).slots()
    batch.drafters = []
    if speculative:
        for _ in batch.slots:
            cache = dspark.DSparkCache.empty(dc, 128, device="cpu")
            batch.drafters.append(SimpleNamespace(cache=cache))
    length = ref.CONV_RING + 1
    transfer(server.session_tensors(length), batch.session_tensors(1, length))

    def check(source, neighbor, restored):
        for name, expected in vars(source).items():
            assert not getattr(neighbor, name).any()
            actual = getattr(restored, name)
            if name in ("k", "v"):
                assert not actual[:, :, length:].any()
                actual, expected = actual[:, :, :length], expected[:, :, :length]
            assert torch.equal(actual, expected), name

    check(solo, *batch.slots)
    if speculative:
        check(draft, batch.drafters[0].cache, batch.drafters[1].cache)


def test_rolling_pages_follow_repeated_visits_and_paired_drafts(requires_cuda):
    device = current_device()
    config = ref.InklingConfig(
        num_layers=2,
        loop_start=0,
        loop_end=2,
        num_passes=2,
        num_kv_heads=1,
        hidden_size=32,
        full_layers=(1,),
    )
    dc = dspark.DSparkConfig(num_kv_heads=1)
    with dynamic_kv(device) as pool:
        n = pool.size // (2 * dc.head_dim)
        target = ref.InklingCache.empty(config, 4 * n, device=device, sequences=2)
        draft = dspark.DSparkCache.empty(dc, 4 * n + 8, device=device, blocks=2)
        assert draft.max_len == 5 * n
    planes = (target.k, target.v, draft.k, draft.v)
    for plane in planes:
        plane[:, :, 0].fill_(1)
    end = 2 * n + 2048
    pool.ensure((p[:, :, :end] for p in planes), start=end - 1)
    for plane in planes:
        plane[:, :, end - 1].fill_(2)
        assert (plane[:, :, end - 1] == 2).all()
    for plane in (target.k, target.v):
        assert plane[:, :, 0, 0].tolist() == [[0, 0], [1, 1]] * 2
    for plane in (draft.k, draft.v):
        assert plane[:, 0, 0, 0].tolist() == [0, 1, 0] * 2
        assert pool.plan(plane[:, :, :end], shared=True) is not None


def test_live_compaction_keeps_dspark_state_until_target_only_promotion(requires_cuda):
    device = current_device()
    config = ref.InklingConfig(
        num_layers=2, loop_start=0, loop_end=2, num_passes=1, num_kv_heads=1, hidden_size=32
    )
    dc = dspark.DSparkConfig(num_layers=1, num_kv_heads=1)
    pair = DecodeBatch.__new__(DecodeBatch)
    wide = DecodeBatch.__new__(DecodeBatch)
    with dynamic_kv(device) as pool:
        n = pool.size // (2 * dc.head_dim)
        wide.slots = ref.InklingCache.empty(config, 4 * n, device=device, sequences=3).slots()
        wide.drafters = []
        pair.slots = wide.slots[:2]
        pair.drafters = [
            SimpleNamespace(
                cache=dspark.DSparkCache.empty(dc, 4 * n, device=device),
                f_rnn=torch.zeros(4, device=device),
            )
            for _ in pair.slots
        ]
        histories = Histories(device)

    live = RequestCache(histories, None, pair, 1)
    live.reserve(0, n + 1)
    for i, view in enumerate(pair.live_tensors(1, n + 1)):
        view.fill_(i + 1)
    live.bind(pair, 0, n + 1)
    for i, view in enumerate(pair.live_tensors(0, n + 1)):
        assert (view == i + 1).all()
    before = pool.mapped_bytes
    live.bind(wide, 0, n + 1)
    assert pool.mapped_bytes == before - 2 * pool.size
    for i, view in enumerate(live.views(n + 1)):
        assert (view == i + 1).all()
    assert not pair.drafters[0].cache.k[:, :, n].count_nonzero()


def test_replacement_convolution_ignores_stale_rows():
    ring = torch.full((ref.CONV_RING, 1), torch.nan, dtype=torch.bfloat16)
    x = ring.new_tensor([[1], [2], [3]])
    ref.conv_history(ring, x[:1], torch.tensor([0]), 4)
    history = ref.conv_history(ring, x[1:], torch.tensor([1, 2]), 4)
    assert torch.equal(history[..., 0], ring.new_tensor([[2, 1, 0, 0], [3, 2, 1, 0]]))


@torch.no_grad()
def test_packed_short_suffix_uses_tiled_attention(requires_sm100_or_sm121, monkeypatch):
    """A scheduler tail shorter than MIN_PREFILL can still attend to a long prefix."""
    # This full-attention model only needs prefill, not a new decode specialization.
    monkeypatch.setattr(DecodeBatch, "capture", lambda self, sampling: None)
    device = current_device()
    weights = random_weights(device, full_layers=(1,))
    layers = tuple(with_quantized_experts(w, NVFP4, i)[0] for i, w in enumerate(weights.layers))
    weights = replace(weights, layers=layers)
    start = prefill.CHUNK
    batch = DecodeBatch(weights, 2, start + 64)
    slot = batch.slots[1]
    gen = torch.Generator(device=device).manual_seed(0)
    slot.k[:, :, :start].normal_(generator=gen)
    slot.v[:, :, :start].normal_(generator=gen)
    expected = clone(slot)
    ids = list(range(17))
    kernels = ref.Kernels(experts=quant.experts_out, attend=flex_attend)
    logits = ref.forward_tokens(
        weights, batch.tokens.new_tensor(ids), start, expected, kernels=kernels
    )
    assert torch.equal(batch.prefill(1, ids, start), logits)
    assert_caches_equal(slot, expected)


@torch.no_grad()
def test_prompt_verifier_uses_the_requested_slot(requires_sm100_or_sm121):
    """A short suffix can overwrite padding but not a neighbor or the solo chat."""
    device = current_device()
    weights = random_weights(device, top_k=8)
    decoder = InklingDecoder(weights, 2, feature_visits=(0, 1, 2))
    solo = ref.InklingCache.empty(weights.config, 64, device=device)
    target = DecoderTargetBlock(decoder, solo)
    prompt = SimpleNamespace(target=target, parallel_prefill=True, reserve_steps=lambda n: None)
    batch = DecodeBatch(weights, 2, 64, prompt=prompt)
    batch.prefill(0, [1, 4, 3])
    batch.prefill(1, [9, 1])
    neighbor = clone(batch.slots[1])
    logits = batch.prefill(0, [2, 7], start=3).clone()
    assert not any(t.any() for t in vars(solo).values())
    assert_caches_equal(batch.slots[1], neighbor)
    for start, block in [(0, [1, 4]), (2, [3, 3]), (3, [2, 7])]:
        scores = decoder.decode_block(
            batch.tokens.new_tensor(block), batch.positions.new_tensor([start]), solo
        )
    assert torch.equal(logits, scores[-1])
    assert_caches_equal(batch.slots[0], solo)


@pytest.mark.parametrize("verify", [2, 4])
@torch.no_grad()
def test_import_solo_after_drained_replay(requires_sm100_or_sm121, verify):
    """Only the anchor needs to be refed; unused solo KV and f_rnn are not part of the prefix.

    Automatic batches verify four tokens for a pair and two on the wider graphs.
    """
    device = current_device()
    weights = random_weights(device, top_k=8)
    c = weights.config
    dc = dspark.DSparkConfig(
        hidden_size=c.hidden_size, num_layers=1, num_q_heads=6, num_kv_heads=2,
        intermediate_size=1024, local_layers=(), target_visits=(0, 1, 2, c.num_visits),
    )  # fmt: skip
    dw = dspark.random_weights(dc, c.vocab_size, c.vocab_size, device=device)
    drafter = DSparkMegakernel(dw, 136, num_drafts=verify - 1)
    cache = ref.InklingCache.empty(c, 128, device=device)
    decoder = InklingDecoder(weights, verify, feature_visits=dc.target_visits[:-1])
    target = DecoderTargetBlock(decoder, cache)
    prompt = SimpleNamespace(
        cache=cache,
        target=target,
        drafter=drafter,
        parallel_prefill=True,
        reserve_steps=lambda n: None,
    )
    wide = DecodeBatch(weights, 4, 128, draft=drafter, prompt=prompt, verify_tokens=2)
    pair = DecodeBatch(
        weights, 2, 128, draft=drafter, prompt=prompt, wider=wide, verify_tokens=verify
    )
    ids = list(range(17))
    target.prefill(ids, 0, drafter)
    target.prefill([10] * SYNC_EVERY, len(ids), drafter)
    drafter.f_rnn.fill_(torch.nan)
    for history in (cache, drafter.cache):
        history.k[:, :, len(ids) :] = torch.nan
        history.v[:, :, len(ids) :] = torch.nan
    pair.prefill(1, ids)
    start = len(ids)
    transfer(serve.session_views(cache, drafter.cache, start), pair.session_tensors(0, start))
    resumed = pair.prefill(0, [37], start).clone()
    fresh = pair.prefill(1, [37], start)
    assert torch.equal(resumed, fresh)
    pair.tokens.fill_(fresh.argmax())
    pair.positions.fill_(start + 1)
    pair.advance()
    assert torch.equal(wide.drafters[0].f_rnn, pair.drafters[1].f_rnn)
    assert torch.isfinite(wide.drafters[0].f_rnn).all()
    end = int(pair.positions[0])
    for slot, reference in (
        (wide.slots[0], pair.slots[1]),
        (wide.drafters[0].cache, pair.drafters[1].cache),
    ):
        assert torch.equal(slot.k[:, :, :end], reference.k[:, :, :end])
        assert torch.equal(slot.v[:, :, :end], reference.v[:, :, :end])
    wide.advance()
    assert wide.readout()[0] == wide.readout()[1]


@pytest.mark.parametrize("width", range(1, 9))
@torch.no_grad()
def test_replace_slot_during_replay(requires_sm100_or_sm121, width):
    device = current_device()
    weights = random_weights(device)
    batch = DecodeBatch(weights, width, 64)
    # Compare against an isolated history with the same arithmetic. Multi-row projections
    # and flash reductions can round differently from the single-row kernel before routing.
    rows = batch.decoder.token_runners.visit.sequences
    if requires_sm100_or_sm121.gb10 and width in (2, 3, 4):
        assert rows == width
    solo = InklingDecoder(weights, sequences=rows)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(ref.CONV_RING + 1)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.advance(2)

    for i, slot in enumerate(batch.slots):
        cache = ref.InklingCache.empty(weights.config, 64, device=device, sequences=rows)
        token = seeds.new_full((rows,), 13 + i if i else 42)
        pos = torch.zeros(rows, device=device, dtype=torch.int32)
        steps = ref.CONV_RING + 3 if i else 2
        for _ in range(steps):
            token.copy_(solo(token, pos, cache).view(rows, -1).argmax(dim=1))
            pos.add_(1)
        assert torch.equal(batch.positions[i : i + 1], pos[:1])
        assert torch.equal(batch.tokens[i : i + 1], token[:1])
        expected = cache.slots()[0]
        assert torch.equal(slot.k[:, :, :steps], expected.k[:, :, :steps])
        assert torch.equal(slot.v[:, :, :steps], expected.v[:, :, :steps])
        for name in ("conv_k", "conv_v", "conv_attn", "conv_mlp"):
            assert torch.equal(getattr(slot, name)[:, :steps], getattr(expected, name)[:, :steps])


@torch.no_grad()
def test_replacement_prefill_matches_fresh_slot(requires_sm100_or_sm121):
    device = current_device()
    batch = DecodeBatch(random_weights(device), 2, 64)
    batch.prefill(0, list(range(ref.CONV_RING)))
    replaced, fresh = batch.slots
    rings = ("conv_k", "conv_v", "conv_attn", "conv_mlp")
    for name in rings:
        getattr(replaced, name).fill_(torch.nan)
    ids = [7, 4, 2]
    assert torch.equal(batch.prefill(0, ids), batch.prefill(1, ids))
    assert torch.equal(replaced.k[:, :, :3], fresh.k[:, :, :3])
    assert torch.equal(replaced.v[:, :, :3], fresh.v[:, :, :3])
    for name in rings:
        assert torch.equal(getattr(replaced, name)[:, :3], getattr(fresh, name)[:, :3]), name


@torch.no_grad()
def test_swap_and_rewind_unequal_prompts(requires_sm100_or_sm121):
    """Replay the same tokens after swapping address-stable slots and rewinding four rows."""
    device = current_device()
    weights = random_weights(device)
    batch = DecodeBatch(weights, 2, 128)
    for i, length in enumerate((14, 63)):
        ids = list(range(1, length + 1))
        batch.tokens[i] = batch.prefill(i, ids).argmax()
        batch.positions[i] = length
    tokens = batch.tokens.clone()
    batch.advance(4)
    expected = [clone(slot) for slot in batch.slots]
    outputs = batch.tokens.clone()
    for slot, saved in zip(batch.slots, reversed(expected), strict=True):
        restore(slot, saved)
    batch.tokens.copy_(tokens.flip(0))
    batch.positions.copy_(batch.positions.flip(0) - 4)
    batch.advance(4)
    assert torch.equal(batch.tokens, outputs.flip(0))
    for slot, saved in zip(batch.slots, reversed(expected), strict=True):
        for name, tensor in vars(slot).items():
            assert torch.equal(tensor, getattr(saved, name)), name


@torch.no_grad()
def test_verifier_output_projection(requires_sm100_or_sm121):
    """Check both O reductions against FP64 before a rounding flip reaches the MLP."""
    device = current_device()
    weights = random_weights(device, top_k=8)
    config, layer = weights.config, weights.layers[0]
    prefix = ref.InklingCache.empty(config, 128, device=device)
    start = ref.CONV_RING - 1
    prompt = torch.arange(start, device=device)
    anchor = ref.forward_tokens(weights, prompt, 0, prefix).argmax()
    for width, steps in ((1, 4), (2, 4), (3, 2)):
        n = width * steps
        cache = ref.InklingCache.empty(config, 128, device=device, sequences=width)
        slot = cache.slots()[0]
        restore(slot, prefix)
        tokens = torch.arange(n, device=device)
        tokens[0] = anchor
        positions = tokens.new_zeros(width)
        positions[0] = start
        h = ref.rms_norm(weights.embed[tokens], weights.embed_norm, config.rms_eps)
        visit = InklingVisitMegakernel(config, (layer,), tokens=n, sequences=width)
        visit(layer, 0, 0, h, [], cache, positions)
        # Use the launch's gated BF16 inputs: ref.attention rounds probabilities before PV.
        packed = visit.last.values("o_in").contiguous()
        inputs = packed.view(torch.bfloat16).view(n, -1)[:steps]
        exact = inputs.double() @ layer.wo.double().T
        rows = (start + torch.arange(steps, device=device)) % ref.CONV_RING
        actual = slot.conv_attn[0, rows].double()
        # Nearest BF16 error plus twice the FP32 accumulation allowance: crossing a
        # midpoint can cost up to twice the sum error. Allow sqrt(K) eps at each
        # row's RMS (~1.2e-6 here; max 2e-7 observed on the first two committed rows).
        rms = exact.square().mean(dim=1, keepdim=True).sqrt()
        allowance = inputs.shape[1] ** 0.5 * torch.finfo(torch.float32).eps * rms
        rounding = (exact.bfloat16() - exact).abs()
        excess = (actual - exact).abs() - rounding
        assert (excess <= 2 * allowance).all(), (width, steps, excess.max())


@pytest.mark.parametrize(
    "width,sampling,promote",
    [
        (2, GREEDY, None),
        (2, Sampling(1.0, 1), None),
        (2, Sampling(1.5, 1), None),
        (5, Sampling(1.0, 1), None),
        (5, GREEDY, None),
        (2, GREEDY, "target"),
        pytest.param(2, GREEDY, "drafts", id="greedy-promotion"),
        pytest.param(2, Sampling(1.0, 1), "drafts", id="sampled-promotion"),
    ],
)
@torch.no_grad()
def test_paired_speculation(requires_sm100_or_sm121, width, sampling, promote):
    """Verify against isolated block forwards, committing only real rows.

    Width 5 exceeds one MMA, so it verifies one slot at a time. Short prefixes keep
    the active KV splits alike, but the O projection also depends on total rows. Pad
    each isolated causal block to the launch width to match that reduction exactly.
    Top-1 sampling exercises rejection deterministically.
    """
    device = current_device()
    weights = random_weights(device, top_k=8)
    config = weights.config
    dc = dspark.DSparkConfig(
        hidden_size=config.hidden_size, num_layers=1, num_q_heads=6, num_kv_heads=2,
        intermediate_size=1024, local_layers=(), target_visits=(0, 1, 2, config.num_visits),
    )  # fmt: skip

    @functools.cache
    def isolated(rows: int) -> InklingDecoder:
        return InklingDecoder(weights, rows, feature_visits=dc.target_visits[:-1])

    steps = 4 if promote == "drafts" else 2
    target = [ref.InklingCache.empty(config, 128, device=device) for _ in range(width)]
    lengths = [15, 63, 12, 11, 10][:width]
    prompts = [torch.arange(n, device=device) for n in lengths]
    # Fix DSpark's proposal to the first history's prediction. The second will reject
    # and overwrite its stale position 64 after the swap, across both KV and ring wraps.
    anchor = ref.forward_tokens(weights, prompts[0], 0, target[0]).argmax()
    first = isolated(steps).decode_block(
        anchor.expand(steps).contiguous(), anchor.new_tensor([15]), target[0]
    )
    forced = first[0].argmax().item()
    dw = dspark.random_weights(dc, config.vocab_size, config.vocab_size, device=device)
    dw.lm_head.zero_()
    dw.fold_weight.zero_()
    dw.fold_bias.zero_()
    dw.fold_bias[forced] = 10.0
    solo = DSparkMegakernel(dw, 136, num_drafts=3 if promote else 1)
    expected = [solo.fork(136) for _ in range(width)]
    wide = None
    if promote == "drafts":
        wide = DecodeBatch(weights, 4, 128, draft=solo, sampling=sampling, verify_tokens=2)
    elif promote:
        wide = DecodeBatch(weights, 4, 128)
    batch = DecodeBatch(
        weights,
        width,
        128,
        draft=solo,
        sampling=sampling,
        wider=wide,
        verify_tokens=steps,
    )
    assert batch.decoder.block_runners.visit.sequences == (2 if width == 2 else 1)
    assert len(batch.pairs) == width // 2
    for draft in batch.drafters:
        assert draft.wkv is solo.wkv and draft.wgu is solo.wgu

    def feed(i, ids, start=0):
        scores, features = dspark.target_forward(
            weights, ids, start, target[i], dc.target_visits, False
        )
        expected[i].commit_rows(features, start)
        logits = batch.prefill(i, ids.tolist(), start)
        assert torch.equal(logits, scores)
        batch.positions[i] = lengths[i] = start + len(ids)
        batch.tokens[i] = logits.argmax()

    def replay(graph=batch):
        verifier = isolated(graph.decoder.block_runners.visit.tokens)
        committed = []
        for i, pos in enumerate(lengths):
            block = graph.tokens.new_tensor(
                [graph.tokens[i].item()] + [forced] * (verifier.block_tokens - 1)
            )
            expected[i].block_states(block[0], block.new_tensor([pos]))
            logits, features = verifier.decode_block(
                block, block.new_tensor([pos]), target[i], features=True
            )
            ids = logits[: graph.decoder.block_tokens].argmax(-1).tolist()
            count = next((j + 1 for j, token in enumerate(ids) if token != forced), len(ids))
            committed.append(ids[:count])
            expected[i].commit_rows(features[:count], pos)
            lengths[i] += count
        graph.advance()
        assert graph.readout()[:width] == committed
        assert graph.positions[:width].tolist() == lengths
        assert graph.tokens[:width].tolist() == [row[-1] for row in committed]
        for i, end in enumerate(lengths):
            draft = graph.drafters[i]
            assert torch.equal(draft.hidden, expected[i].hidden)
            assert torch.equal(draft.f_rnn, expected[i].f_rnn)
            live = torch.arange(end - len(committed[i]), end, device=device) % ref.CONV_RING
            assert torch.equal(graph.slots[i].conv_attn[:, live], target[i].conv_attn[:, live])
            for cache, wanted in ((graph.slots[i], target[i]), (draft.cache, expected[i].cache)):
                assert torch.equal(cache.k[:, :, :end], wanted.k[:, :, :end])
                assert torch.equal(cache.v[:, :, :end], wanted.v[:, :, :end])

    for i, prompt in enumerate(prompts):
        feed(i, prompt[:8])
        feed(i, prompt[8:], 8)
    replay()
    assert lengths[:2] == [17, 64]

    # Exchange histories in place without moving any address captured by the graph.
    def history(index):
        draft = batch.drafters[index]
        return [*vars(batch.slots[index]).values(), draft.cache.k, draft.cache.v, draft.f_rnn]

    for a, b in zip(history(0), history(1), strict=True):
        tmp = a.clone()
        a.copy_(b)
        b.copy_(tmp)
    for rows in (lengths, target, expected):
        rows[:2] = rows[1::-1]
    for rows in (batch.tokens, batch.positions):
        rows[:2].copy_(rows[:2].flip(0))
    batch.epochs.remaining = 0  # Reset captured launch epochs before reusing the slots.
    replay()
    for pair in batch.pairs:
        assert pair.launch.state.tolist() == [1, 0]
    feed(0, prompts[0][:3])
    replay()
    if promote:
        assert solo.num_drafts == 3
        assert wide.positions[:2].tolist() == lengths
        assert torch.equal(wide.tokens[:2], batch.tokens)
        for i in range(2):
            assert_caches_equal(wide.slots[i], batch.slots[i])
        if promote == "drafts":
            replay(wide)
        else:
            wide.advance()
            assert wide.positions[:2].tolist() == [n + 1 for n in lengths]
    assert not solo.cache.k.any() and not solo.cache.v.any() and not solo.f_rnn.any()
    for launch in (solo.ctx, solo.head, solo.backbone):
        assert not launch.state.any() and not launch.scratch.any()
