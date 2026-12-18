"""Independent Glimmer histories survive slot replacement in a captured batch."""

from types import SimpleNamespace

import pytest
import torch

from mega_decode.glimmer import chat, layer, modelopt, packing, ref, serve
from mega_decode.glimmer.batch import DecodeBatch, check_spec_width
from mega_decode.glimmer.dflash import DFlash
from mega_decode.glimmer.runner import Target
from mega_decode.megakernel.batch import UnsupportedBatch
from mega_decode.megakernel.chat import ChatOptions
from mega_decode.megakernel.device import Hardware, current_device
from mega_decode.megakernel.history import transfer
from mega_decode.megakernel.sampling import GREEDY, Sampling

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_dflash import models  # noqa: F401
from .test_glimmer_layer import _graph_names, mixed_weights  # noqa: F401
from .test_glimmer_ref import tiny_model  # noqa: F401


def test_prompt_suffix_validated_before_any_chunk_and_all_taps_committed(tiny_model):  # noqa: F811
    weights = ref.weights_from_state_dict(tiny_model.config.text_config, tiny_model.state_dict())
    ids = list(range(8))
    cache = ref.Cache.empty(weights.config, len(ids), device="cpu", sequences=2)
    taps = (2, 0)
    logits, features = ref.forward_tokens(weights, cache.slot(0), torch.tensor(ids), 0, taps=taps)
    committed = torch.full_like(features, torch.nan)
    slot = cache.slot(1)
    slot.k.fill_(torch.nan)

    def commit(rows: torch.Tensor, positions: torch.Tensor) -> None:
        committed.index_copy_(0, positions, rows)

    def feed(suffix: list[int], start: int) -> torch.Tensor:
        return chat.prefill(weights, slot, suffix, start, chunk_size=3, taps=taps, commit=commit)

    for suffix, start in (([], 0), ([1], -1), (ids, 1)):
        with pytest.raises(ValueError, match="nonempty Glimmer prompt suffix"):
            feed(suffix, start)
    assert slot.k.isnan().all() and committed.isnan().all()
    feed(ids[:1], 0)
    last = feed(ids[1:], 1)
    torch.testing.assert_close(last, logits[-1], rtol=0, atol=0)
    torch.testing.assert_close(committed, features, rtol=0, atol=0)


@pytest.mark.parametrize("speculative", [False, True])
def test_resume_chunked_prefill_via_solo(models, speculative):  # noqa: F811
    target, assistant = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    # Use the real packed cache views and prefill without capturing a GPU graph.
    batch = DecodeBatch.__new__(DecodeBatch)
    batch.weights = weights
    batch.prefill_chunk = chat.CHUNK
    batch.taps = tuple(assistant.config.target_layer_ids)
    packed = ref.Cache.empty(weights.config, 1088, device="cpu", sequences=2)
    batch.slots = [packed.slot(i) for i in range(2)]
    capacity = packed.max_len + assistant.config.block_size - 2
    draft = ref.Cache.empty(assistant.config, capacity, device="cpu", sequences=2)
    batch.drafter = SimpleNamespace(model=assistant, cache=draft)
    for cache in (packed, draft):
        cache.k.fill_(torch.nan)
        cache.v.fill_(torch.nan)
    model = SimpleNamespace(
        tokenizer=None,
        cache=ref.Cache.empty(weights.config, 2048, device="cpu"),
        drafter=SimpleNamespace(cache=ref.Cache.empty(assistant.config, 2048, device="cpu")),
    )
    server = serve.GlimmerServer(SimpleNamespace(model=model))
    prefix = list(range(13))
    start = len(prefix)
    batch.prefill(0, prefix)
    transfer(batch.session_tensors(0, start), server.session_tensors(start))
    if not speculative:
        batch.drafter, batch.taps = None, ()
    transfer(server.session_tensors(start), batch.session_tensors(1, start))

    chunk = list(range(128)) * 8
    end = start + len(chunk)
    for index in range(2):
        batch.prefill(index, chunk, start)
    batch.prefill(1, [97] * 7, end)  # A discarded block at the next chunk boundary.
    expected = batch.prefill(0, [5, 7], end)
    assert torch.equal(batch.prefill(1, [5, 7], end), expected)
    for cache in (packed, draft) if speculative else (packed,):
        for tensor in (cache.k, cache.v):
            assert torch.equal(tensor[:, 0, : end + 2], tensor[:, 1, : end + 2])


def test_batch_is_not_a_b200_verification_block(monkeypatch):
    """The B200 mixed target can only verify consecutive tokens, even at matching width."""
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((10, 0), 148, 232448))
    config = ref.MuseGlimmerTextConfig()
    with torch.device("meta"):
        norm = torch.empty(config.hidden_size, dtype=torch.bfloat16)
        matrices = {
            field: torch.empty(n, k, dtype=torch.bfloat16)
            for field, n, k in ref._projections(config).values()
        }
        n, k = matrices["down_proj"].shape
        matrices["down_proj"] = modelopt.NVFP4(
            torch.empty(n, k // 2, dtype=torch.uint8),
            torch.empty(n, k // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
        )
    layers = (ref.Layer(norm, norm, norm, norm, **matrices),)
    cache = ref.Cache.empty(config, 64, device="meta", sequences=16)
    block = layer.Layers(config, layers, cache.slot(0), 16)
    batch = layer.Layers(config, layers, cache, 16)
    assert block.op.fixed_tokens == 16
    assert all(isinstance(op, layer.LayerKernel) for _, op, _ in batch.kernels())


def test_packed_solo_weights_cannot_be_reinterpreted_as_batch_weights():
    config = ref.MuseGlimmerTextConfig()
    with torch.device("meta"):
        h = config.hidden_size
        norm = torch.empty(h, dtype=torch.bfloat16)
        matrices = {
            field: torch.empty(packing.packed_shape(n, k), dtype=torch.bfloat16)
            for field, n, k in ref._projections(config).values()
        }
        layers = (ref.Layer(norm, norm, norm, norm, **matrices),)
        embed = torch.empty(config.vocab_size, h, dtype=torch.bfloat16)
        weights = ref.Weights(config, embed, embed, layers, norm)
        with pytest.raises(UnsupportedBatch, match="row-major"):
            DecodeBatch(weights, 2, 64)


def test_dflash_grid_needs_the_full_noise_block_per_slot(monkeypatch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((12, 1), 48, 101376))
    config = ref.MuseGlimmerAssistantConfig()
    block = config.block_size
    check_spec_width(3, block, 48)
    cache = ref.Cache.empty(config, block, device="meta", sequences=3)
    noise = layer.Layers(config, (), cache, 3 * block)
    assert noise.op.groups == 6  # All 48 rows share each weight tile in eight-row MMAs.
    with pytest.raises(ValueError, match="full noise block"):
        layer.Layers(config, (), cache, 3 * 2)
    with pytest.raises(ValueError, match="equally sized"):
        layer.Layers(config, (), cache, 4)
    check_spec_width(4, block, 48)
    cache = ref.Cache.empty(config, block, device="meta", sequences=4)
    assert layer.Layers(config, (), cache, 4 * block).op.groups == 8
    with pytest.raises(layer.LayerCapacityError, match="at most 4"):
        check_spec_width(5, block, 48)
    cache = ref.Cache.empty(config, block, device="meta", sequences=5)
    with pytest.raises(layer.LayerCapacityError, match="64 rows"):
        layer.Layers(config, (), cache, 5 * block)


def test_local_dflash_width_rejected_before_batch_allocations(monkeypatch):
    monkeypatch.setattr(
        "mega_decode.glimmer.batch.hardware", lambda device: Hardware((12, 1), 48, 101376)
    )
    config = ref.MuseGlimmerAssistantConfig(block_size=8)
    draft = SimpleNamespace(model=SimpleNamespace(config=config), num_drafts=1)
    embed = torch.empty(0, device="meta")
    weights = ref.Weights(ref.MuseGlimmerTextConfig(), embed, embed, (), embed)
    monkeypatch.setattr(
        torch, "zeros", lambda *args, **kwargs: pytest.fail("allocated batch state")
    )
    with pytest.raises(UnsupportedBatch, match="at most 8"):
        DecodeBatch(weights, 9, 64, draft=draft)


def test_verifier_specializes_on_groups_of_eight_across_slots(monkeypatch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((12, 1), 48, 101376))
    config = ref.MuseGlimmerTextConfig()
    cache = ref.Cache.empty(config, 16, device="meta", sequences=3)

    def kernels(steps: int) -> list[tuple]:
        return layer.Layers(config, (), cache, 3 * steps).kernels()

    assert kernels(13) != kernels(14) == kernels(16)  # 39 vs 42 and 48 rows.


def test_int32_offsets_cover_all_slots_in_a_layer(monkeypatch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((12, 1), 48, 101376))
    config = ref.MuseGlimmerTextConfig()
    capacity = 2**31 // (4 * config.num_key_value_heads * config.head_dim)
    cache = ref.Cache.empty(config, capacity, device="meta", sequences=4)
    with pytest.raises(layer.LayerCapacityError, match="int32"):
        layer.Layers(config, (), cache, 4)
    # One slot at a time still fits, as do fewer rows of the same length.
    layer.Layers(config, (), cache.slot(3), 1)
    smaller = ref.Cache.empty(config, capacity, device="meta", sequences=3)
    short = ref.Cache.empty(config, 6, device="meta", sequences=4)
    assert (
        layer.Layers(config, (), smaller, 3).kernels()
        == layer.Layers(config, (), short, 4).kernels()
    )


@pytest.mark.parametrize(
    "width", [1, 2, 3, 4, 8, 9, 16, 17, pytest.param(None, id="grid-overflow")]
)
@torch.no_grad()
def test_replace_slot_during_replay(checkpoint, width, monkeypatch):  # noqa: F811
    device = current_device()
    weights = ref.load_weights(checkpoint, device=device)
    overflow = width is None
    if overflow:
        width = 5
        monkeypatch.setattr(layer, "row_capacity", lambda sms: 4)
    batch = DecodeBatch(weights, width, 6)
    assert (batch.layers is None) == overflow
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(4)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.advance(2)

    for i, slot in enumerate(batch.slots):
        solo = Target(weights, ref.Cache.empty(weights.config, 6, device=device))
        token = seeds[i : i + 1].clone() if i else seeds.new_tensor([42])
        pos = torch.zeros(1, device=device, dtype=torch.int32)
        length = 6 if i else 2
        for _ in range(length):
            token.copy_(solo.step(token, pos).argmax())
            pos.add_(1)
        assert torch.equal(batch.positions[i : i + 1], pos)
        assert torch.equal(batch.tokens[i : i + 1], token)
        for actual, expected in ((slot.k, solo.cache.k), (slot.v, solo.cache.v)):
            torch.testing.assert_close(actual[:, :length], expected[:, :length], rtol=0, atol=0)


@torch.no_grad()
def test_fused_mixed_batch_with_unequal_prompts(mixed_weights):  # noqa: F811
    weights = mixed_weights
    device = weights.embed.device
    lengths = [1, 18, 21, 32]  # Cross the 19-token sliding window at different steps.
    batch = DecodeBatch(weights, len(lengths), 37)
    solos = [Target(weights, ref.Cache.empty(weights.config, 37, device=device)) for _ in lengths]

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits = batch.project()
    graph.instantiate()
    names = _graph_names(graph)
    assert sum("glimmer_layer_target" in name for name in names) == len(weights.layers)

    def prefill(i: int, length: int, first_token: int) -> None:
        ids = list(range(first_token, first_token + length))
        last = batch.prefill(i, ids)
        start = 0
        for chunk in batch.tokens.new_tensor(ids).split(chat.CHUNK):
            expected, _ = ref.forward_tokens(weights, solos[i].cache, chunk, start, last_only=True)
            start += len(chunk)
        torch.testing.assert_close(last, expected[0], rtol=0, atol=0)
        batch.tokens[i] = last.argmax()
        batch.positions[i] = length
        for cache in (batch.slots[i].k, batch.slots[i].v):
            cache[:, length:].fill_(torch.nan)

    for i, length in enumerate(lengths):
        prefill(i, length, 11 * i + 1)
    for step in range(4):
        if step == 2:
            lengths[2] = 3
            prefill(2, lengths[2], 101)
        graph.replay()
        expected = torch.stack(
            [
                solo.step(batch.tokens[i : i + 1], batch.positions.new_tensor([lengths[i]]))
                for i, solo in enumerate(solos)
            ]
        )
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        batch.advance()
        assert torch.equal(batch.tokens, expected.argmax(dim=1))
        for i, solo in enumerate(solos):
            lengths[i] += 1
            n = lengths[i]
            slot = batch.slots[i]
            for actual, want in ((slot.k, solo.cache.k), (slot.v, solo.cache.v)):
                torch.testing.assert_close(actual[:, :n], want[:, :n], rtol=0, atol=0)
                assert actual[:, n:].isnan().all()
        assert batch.positions.tolist() == lengths


def solo_draft_logits(
    drafts: list[DFlash], anchors: torch.Tensor, lengths: list[int]
) -> torch.Tensor:
    # Project denoised rows together: cuBLAS and the NVFP4 head can both change reduction
    # order with the number of rows, unlike the fused layer projections.
    hidden = []
    for i, (draft, length) in enumerate(zip(drafts, lengths, strict=True)):
        ids = torch.cat((anchors[i : i + 1], draft.masks))
        x = torch.nn.functional.embedding(ids, draft.embed)
        draft.layers(x, ids.new_tensor([length]))
        hidden.append(draft.model.norm(x[1 : draft.num_drafts + 1]))
    return ref.linear(torch.cat(hidden), drafts[0].lm_head).float()


@pytest.mark.parametrize("lengths", [[3, 8, 13], [3, 8, 13, 16]])
@torch.no_grad()
def test_mixed_dflash_at_gb10_grid_limit(checkpoint, mixed_weights, lengths):  # noqa: F811
    """Check every target and draft row at and beyond one row per Spark CTA."""
    weights = mixed_weights
    device = weights.embed.device
    steps, capacity = 16, 32
    drafts = [DFlash(checkpoint / "assistant", weights, capacity, steps) for _ in lengths]
    batch = DecodeBatch(weights, len(lengths), capacity, draft=drafts[0])
    targets = []
    for i, (length, draft) in enumerate(zip(lengths, drafts, strict=True)):
        ids = list(range(10 * i, 10 * i + length))
        last = batch.prefill(i, ids)
        cache = ref.Cache.empty(weights.config, capacity, device=device)
        targets.append(Target(weights, cache, steps, draft.taps))
        tokens = batch.tokens.new_tensor(ids)
        logits, taps = ref.forward_tokens(
            weights, cache, tokens, 0, taps=draft.taps, last_only=True
        )
        torch.testing.assert_close(last, logits[0], rtol=0, atol=0)
        draft.commit(taps, torch.arange(length, device=device))
        batch.positions[i] = length
        batch.tokens[i] = last.argmax()

    logits = solo_draft_logits(drafts, batch.tokens, lengths)
    proposals = logits.argmax(-1).view(len(lengths), -1)
    blocks = torch.cat((batch.tokens[:, None], proposals), dim=1)
    # Quantized logits depend on the head's row count. Compute each history
    # independently, then project all the isolated hidden rows together.
    hidden = ref.rms_norm(
        torch.nn.functional.embedding(blocks, weights.embed), weights.config.rms_norm_eps
    )
    features = [
        target.layers(row, batch.tokens.new_tensor([length]))
        for row, length, target in zip(hidden, lengths, targets, strict=True)
    ]
    verified = ref.logits(weights, hidden.flatten(0, 1)).view(len(lengths), steps, -1).argmax(-1)
    replies = []
    for row, guesses in zip(verified.tolist(), proposals.tolist(), strict=True):
        count = 1
        for proposed, token in zip(guesses, row[:-1], strict=True):
            if proposed != token:
                break
            count += 1
        replies.append(row[:count])
    for length, draft, taps, reply in zip(lengths, drafts, features, replies, strict=True):
        pos = batch.tokens.new_tensor([length])
        draft.commit(taps, pos + draft.offsets, last=pos.new_tensor([len(reply) - 1]))

    batch.advance()
    assert batch.readout() == replies
    assert batch.tokens.tolist() == [row[-1] for row in replies]
    assert batch.positions.tolist() == [
        start + len(row) for start, row in zip(lengths, replies, strict=True)
    ]
    for i, (length, target, draft) in enumerate(zip(lengths, targets, drafts, strict=True)):
        for actual, expected in (
            (batch.slots[i], target.cache),
            (batch.drafter.cache.slot(i), draft.cache),
        ):
            end = length + steps
            for got, want in ((actual.k, expected.k), (actual.v, expected.v)):
                torch.testing.assert_close(got[:, :end], want[:, :end], rtol=0, atol=0)


@pytest.mark.parametrize("steps,sampling", [(2, GREEDY), (7, Sampling(1.0, 1)), (16, GREEDY)])
@torch.no_grad()
def test_paired_dflash_replay(checkpoint, steps, sampling):  # noqa: F811
    """Compare both native caches to solo block forwards, including overwritten rows."""
    device = current_device()
    options = ChatOptions("megakernel-spec", max_len=96, verify_tokens=steps)
    solos = [chat.load_chat_model(checkpoint, options, device=device) for _ in range(2)]
    weights = solos[0].weights
    source = DFlash(checkpoint / "assistant", weights, options.max_len, steps)
    untouched = (source.cache.k, source.cache.v, source.context.out)
    for tensor in untouched:
        tensor.fill_(torch.nan)
    batch = DecodeBatch(weights, 2, options.max_len, draft=source, sampling=sampling)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        batch.step(sampling)
    graph.instantiate()
    names = _graph_names(graph)
    for kind, count in (
        ("glimmer_layer_target", len(weights.layers)),
        ("glimmer_layer_draft", len(source.model.layers)),
        ("glimmer_commit_context", 1),
        ("commit_kv", 1),
    ):
        assert sum(kind in name for name in names) == count

    lengths = [0, 0]

    def feed(i: int, ids: list[int], start: int = 0) -> None:
        last = batch.prefill(i, ids, start)
        expected = solos[i].prefill(ids, start)
        torch.testing.assert_close(last, expected, rtol=0, atol=0)
        lengths[i] = start + len(ids)
        batch.positions[i] = lengths[i]
        batch.tokens[i] = last.argmax()

    feed(0, list(range(13)))
    feed(1, list(range(17, 30)))
    batch.advance()  # Discard an idle replay after the first prompt chunk.
    batch.prefill(1, [0] * 13)  # Restore this prefix into a reused slot.
    server = serve.GlimmerServer(SimpleNamespace(model=solos[1]))
    transfer(server.session_tensors(13), batch.session_tensors(1, 13))
    feed(0, list(range(13, 19)), 13)
    feed(1, list(range(30, 42)), 13)
    for i, start in enumerate(lengths):
        for cache in (batch.slots[i], batch.drafter.cache.slot(i)):
            cache.k[:, start:].fill_(torch.nan)
            cache.v[:, start:].fill_(torch.nan)

    _, q = batch.drafter.propose(batch.tokens, batch.positions, Sampling(1.0))
    logits = solo_draft_logits([solo.drafter for solo in solos], batch.tokens, lengths)
    expected = logits.softmax(-1)
    torch.testing.assert_close(q.flatten(0, 1), expected, rtol=0, atol=0)
    for solo in solos:
        head = solo.weights.lm_head
        head[1].copy_(-head[0])
        head[2:].zero_()

    for step in range(4):
        if step == 2:
            feed(0, [35, 37], 15)  # Rewind into the prompt.
            feed(1, [1, 2, 3])  # Replace just this slot.
        expected = []
        for i, (solo, start) in enumerate(zip(solos, lengths, strict=True)):
            pos = batch.tokens.new_tensor([start])
            anchor = batch.tokens[i : i + 1]
            # Find an accepted and a rejected first draft on the same replay, without
            # assuming that a random checkpoint's winning IDs are portable across GPUs.
            for candidate in range(64):
                if step == 0:
                    anchor.fill_(candidate)
                drafts = solo.drafter.propose(anchor, pos)
                logits, taps = solo.target(torch.cat((anchor, drafts)), pos)
                verified = logits.argmax(-1).tolist()
                count = 1
                for proposed, token in zip(drafts.tolist(), verified[:-1], strict=True):
                    if proposed != token:
                        break
                    count += 1
                if step or (count > 1) == (i == 0):
                    break
            else:
                pytest.fail("could not find divergent accept lengths")
            expected.append(verified[:count])
            solo.drafter.commit(
                taps, pos + source.offsets[:steps], last=pos.new_tensor([count - 1])
            )
        batch.advance()
        assert batch.readout() == expected
        for i, (solo, start) in enumerate(zip(solos, lengths, strict=True)):
            for actual, want, rows in (
                (batch.slots[i], solo.cache, steps),
                (batch.drafter.cache.slot(i), solo.drafter.cache, len(source.offsets)),
            ):
                for got, ref_kv in ((actual.k, want.k), (actual.v, want.v)):
                    end = start + rows
                    torch.testing.assert_close(got[:, :end], ref_kv[:, :end], rtol=0, atol=0)
            lengths[i] += len(expected[i])
        assert batch.positions.tolist() == lengths
        assert batch.tokens.tolist() == [row[-1] for row in expected]
    assert all(tensor.isnan().all() for tensor in untouched)
