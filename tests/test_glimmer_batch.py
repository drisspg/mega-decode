"""Independent Glimmer histories survive slot replacement in a captured batch."""

from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import MuseGlimmerTextConfig

from mega_decode import runtime
from mega_decode.glimmer import chat, dflash, layer, modelopt, packing, prefill, ref, serve
from mega_decode.glimmer.batch import BatchDFlash, DecodeBatch, check_spec_width
from mega_decode.glimmer.dflash import (
    DFlash,
    DFlash2Config,
    _rms_norm,
    denoise_blocks,
    load_dflash2_weights,
    prefill_context,
)
from mega_decode.glimmer.draft_sm100 import DraftKernel
from mega_decode.glimmer.draft_sm100_quant import W4DraftKernel
from mega_decode.glimmer.draft_sm100_tmem import BatchDraftKernel
from mega_decode.glimmer.runner import Target
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import spec
from mega_decode.megakernel.batch import UnsupportedBatch
from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.device import Hardware, current_device, hardware
from mega_decode.megakernel.dynamic import SharedPrefix, dynamic_kv
from mega_decode.megakernel.history import transfer
from mega_decode.megakernel.kv_cache import planes
from mega_decode.megakernel.sampling import GREEDY, Sampling, categorical, probabilities
from mega_decode.megakernel.scheduler import CHECKPOINT, Scheduler

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_dflash import (
    assert_head_matches_selector,
    dflash2_models,  # noqa: F401
    full_head_draft,
    make_dflash2_state,
    save_dflash2_checkpoint,
)
from .test_glimmer_layer import _graph_names, hybrid, mixed_weights  # noqa: F401
from .test_glimmer_ref import tiny_model  # noqa: F401


def _make_dflash2_dir(
    tmp_path, weights: ref.Weights, *, quantized: bool = False, head_dim: int = 128
):
    tc = weights.config
    cfg = DFlash2Config(
        hidden_size=tc.hidden_size,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        vocab_size=tc.vocab_size,
        mask_token_id=tc.vocab_size - 1,
        sliding_window=24,
        target_layer_ids=(0, 2),
        block_size=16,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    out = tmp_path / f"dflash2_{'nvfp4' if quantized else 'bf16'}_{head_dim}"
    save_dflash2_checkpoint(out, cfg, quantized=quantized)
    return out


def oracle_hidden(draft: DFlash, anchor: torch.Tensor, start: int) -> torch.Tensor:
    """The PyTorch denoiser's normalized draft rows over ``draft``'s own history, for the block
    whose anchor sits at ``start``."""
    x = modelopt.embedding(torch.cat((anchor.reshape(1), draft.masks)), draft.embed)
    pos = torch.tensor([start], device=x.device)
    x = denoise_blocks(draft.weights, draft.cache, x, pos, draft.offsets, draft.slot_bases)
    return _rms_norm(x[1 : draft.num_drafts + 1], draft.weights.norm, draft.config.rms_norm_eps)


def assert_draft_rows(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """A slot's draft rows against the oracle's on the same history. The layer kernels and the
    PyTorch denoiser reduce in different orders, so rows agree in direction and scale, which
    another slot's history or anchor does not."""
    actual, expected = actual.float(), expected.float()
    assert torch.nn.functional.cosine_similarity(actual, expected, dim=-1).min() > 0.999
    assert ((actual - expected).norm(dim=-1) <= 0.05 * expected.norm(dim=-1)).all()


def _bind_cpu_slots(batch: DecodeBatch) -> None:
    draft = batch.drafter
    binding = prefill.for_serving(batch.weights, draft.weights if draft is not None else None)
    batch.prefill_slots = [
        binding.capture(slot, draft.cache.slot(i) if draft is not None else None)
        for i, slot in enumerate(batch.slots)
    ]


@pytest.mark.parametrize("spark_nvfp4", [False, True])
def test_admission_interval_does_not_reduce_prefill_capacity(tiny_model, monkeypatch, spark_nvfp4):  # noqa: F811
    weights = ref.weights_from_state_dict(tiny_model.config.text_config, tiny_model.state_dict())
    binding = prefill.for_serving(weights, None)
    binding.encoder = Mock() if spark_nvfp4 else None
    monkeypatch.setattr(prefill, "for_serving", lambda *args, **kwargs: binding)
    monkeypatch.setattr("mega_decode.glimmer.batch.Layers", Mock())
    monkeypatch.setattr(DecodeBatch, "kernels", lambda self: [])
    monkeypatch.setattr(DecodeBatch, "capture", lambda *args: None)
    batch = DecodeBatch(weights, 2, 32)
    assert batch.prefill_chunk == (512 if spark_nvfp4 else None)
    assert [slot.chunk_size for slot in batch.prefill_slots] == [chat.CHUNK] * 2


def test_prompt_suffix_validated_before_any_chunk_and_all_taps_committed(tiny_model):  # noqa: F811
    weights = ref.weights_from_state_dict(tiny_model.config.text_config, tiny_model.state_dict())
    ids = list(range(8))
    cache = ref.Cache.empty(weights.config, len(ids), device="cpu", sequences=2)
    taps = (2, 0)
    logits, features = ref.forward_tokens(weights, cache.slot(0), torch.tensor(ids), 0, taps=taps)
    committed = torch.full_like(features, torch.nan)
    slot = cache.slot(1)
    slot.k.fill_(torch.nan)

    def commit(rows: torch.Tensor, positions: torch.Tensor, kernels: ref.Kernels) -> None:
        committed.index_copy_(0, positions, rows)

    def feed(suffix: list[int], start: int) -> torch.Tensor:
        return prefill.prompt(weights, slot, suffix, start, chunk_size=3, taps=taps, commit=commit)

    for suffix, start in (([], 0), ([1], -1), (ids, 1)):
        with pytest.raises(ValueError, match="nonempty Glimmer prompt suffix"):
            feed(suffix, start)
    assert slot.k.isnan().all() and committed.isnan().all()
    feed(ids[:1], 0)
    last = feed(ids[1:], 1)
    torch.testing.assert_close(last, logits[-1], rtol=0, atol=0)
    torch.testing.assert_close(committed, features, rtol=0, atol=0)


@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
@pytest.mark.parametrize("speculative", [False, True])
def test_resume_chunked_prefill_via_solo(tmp_path, dflash2_models, speculative, kv):  # noqa: F811
    target, config = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    # Use the real packed cache views and prefill without capturing a GPU graph.
    batch = DecodeBatch.__new__(DecodeBatch)
    batch.weights = weights
    batch.prefill_chunk = chat.CHUNK
    batch.taps = config.target_layer_ids
    packed = ref.Cache.empty(weights.config, 1088, device="cpu", sequences=2, kv=kv)
    batch.slots = [packed.slot(i) for i in range(2)]
    capacity = packed.max_len + config.block_size - 2
    draft = ref.Cache.empty(config, capacity, device="cpu", sequences=2)
    batch.drafter = SimpleNamespace(
        weights=load_dflash2_weights(tmp_path, device="cpu"), cache=draft
    )
    for cache in (packed, draft):
        for plane in cache.session_views(cache.max_len):
            plane.view(torch.uint8).fill_(0xFF)  # NaN in BF16 and in an NVFP4 scale
    model = SimpleNamespace(
        tokenizer=None,
        cache=ref.Cache.empty(weights.config, 2048, device="cpu", kv=kv),
        drafter=SimpleNamespace(cache=ref.Cache.empty(config, 2048, device="cpu")),
    )
    server = serve.GlimmerServer(SimpleNamespace(model=model))
    prefix = list(range(13))
    start = len(prefix)
    _bind_cpu_slots(batch)
    batch.prefill(0, prefix)
    transfer(batch.session_tensors(0, start), server.session_tensors(start))
    if not speculative:
        batch.drafter, batch.taps = None, ()
        _bind_cpu_slots(batch)
    transfer(server.session_tensors(start), batch.session_tensors(1, start))

    chunk = list(range(128)) * 8
    end = start + len(chunk)
    for index in range(2):
        batch.prefill(index, chunk, start)
    batch.prefill(1, [97] * 7, end)  # A discarded block at the next chunk boundary.
    expected = batch.prefill(0, [5, 7], end)
    assert torch.equal(batch.prefill(1, [5, 7], end), expected)
    for cache in (packed, draft) if speculative else (packed,):
        slots = (cache.slot(index).session_views(end + 2) for index in range(2))
        for first, second in zip(*slots, strict=True):
            assert torch.equal(first.float(), second.float())  # as values: NaN equals nothing


def test_only_prefill_dispatches_bound_kernels(
    tmp_path,
    dflash2_models,  # noqa: F811
    monkeypatch,
):
    target, config = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    ids = [1, 2, 3]
    draft = dflash.ReferenceDFlash(tmp_path, weights, 32, tokens=len(ids))
    cache = ref.Cache.empty(weights.config, 32, device="cpu")
    oracle = ref.ReferenceTarget(weights, cache, len(ids), draft.taps)
    solo = chat.GlimmerChatModel.__new__(chat.GlimmerChatModel)
    solo.weights, solo.cache, solo.target, solo.drafter = weights, cache, oracle, draft
    batch = DecodeBatch.__new__(DecodeBatch)
    batch.weights, batch.prefill_chunk, batch.taps = weights, chat.CHUNK, draft.taps
    batch.slots = [ref.Cache.empty(weights.config, 32, device="cpu")]
    batch.drafter = BatchDFlash.__new__(BatchDFlash)
    batch.drafter.weights = draft.weights
    batch.drafter.cache = ref.Cache.empty(config, 32, device="cpu", sequences=1)
    batch.drafter.offsets = draft.offsets[: len(ids)]
    batch.drafter.kv = None
    seen = set()

    def linear(x, weight):
        seen.add(id(weight))
        return ref.linear(x, weight)

    def qk(q, k, eps, scale, rope):
        d = weights.config.head_dim
        return q.view(len(q), -1, d), k.view(len(k), -1, d)

    kernels = ref.Kernels(linear=linear, qk=qk).compose_projections()
    names = (
        "centered_norm",
        "post_norm",
        "post_pre",
        "attention_gate",
        "attention_inputs",
        "mlp",
        "qk",
    )
    ops = {name: Mock(wraps=getattr(kernels, name)) for name in names}
    monkeypatch.setattr(prefill, "KERNELS", replace(kernels, **ops))
    solo.prefill_slot = prefill.for_serving(weights, draft.weights).capture(cache, draft.cache)
    _bind_cpu_slots(batch)
    layer, context = weights.layers[0], draft.weights.layers[0]
    required = {
        id(w) for w in (layer.q, layer.down_proj, draft.weights.fc, context.k_proj, context.v_proj)
    }
    for feed in (lambda: solo.prefill(ids, 0), lambda: batch.prefill(0, ids)):
        feed()
        assert required <= seen
        for op in ops.values():
            assert op.called
            op.reset_mock()
        seen.clear()

    tokens = torch.tensor(ids)
    ref.forward_tokens(weights, cache, tokens, 0)
    # The reference verifier normally runs FlashAttention, unavailable on CPU.
    monkeypatch.setattr(ref, "varlen_attn", lambda q, *args, **kwargs: torch.zeros_like(q))
    start = torch.tensor([0])
    _, features = oracle(tokens, start)
    draft.commit(features, torch.arange(len(ids)))
    batch.drafter.commit(features, start)
    assert not seen
    for op in ops.values():
        op.assert_not_called()


def test_batch_is_not_a_b200_verification_block(monkeypatch):
    """A 16-slot one-token batch is not one consecutive B200 verify block."""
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


@pytest.mark.parametrize(
    "slots,steps,kv",
    [(5, 16, "bf16"), (2, 8, "bf16"), (2, None, "bf16"), (2, 16, "nvfp4")],
)
def test_packed_batch_requires_full_verify_blocks_and_bf16_kv(monkeypatch, slots, steps, kv):
    for module in ("mega_decode.glimmer.batch", "mega_decode.glimmer.layer"):
        monkeypatch.setattr(f"{module}.hardware", lambda device: Hardware((10, 3), 152, 232448))
    draft = (
        None
        if steps is None
        else SimpleNamespace(config=DFlash2Config(), num_drafts=steps - 1, taps=())
    )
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
        with pytest.raises(UnsupportedBatch, match="BF16 KV"):
            DecodeBatch(weights, slots, 64, draft=draft, kv=kv)


def test_dflash_grid_needs_the_full_noise_block_per_slot(monkeypatch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((12, 1), 48, 101376))
    config = DFlash2Config()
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
    config = DFlash2Config(block_size=8)
    draft = SimpleNamespace(config=config, num_drafts=1)
    embed = torch.empty(0, device="meta")
    weights = ref.Weights(ref.MuseGlimmerTextConfig(), embed, embed, (), embed)
    monkeypatch.setattr(
        torch, "zeros", lambda *args, **kwargs: pytest.fail("allocated batch state")
    )
    with pytest.raises(UnsupportedBatch, match="at most 8"):
        DecodeBatch(weights, 9, 64, draft=draft)


def test_dflash_batch_beyond_int32_kv_offsets_is_unsupported(monkeypatch):
    """Eight 1,048,576-token slots of the published target reach 2**31 KV elements a layer,
    which a speculative batch, verifying every slot in one launch, cannot address: the runtime
    then decodes serially."""
    for module in ("mega_decode.glimmer.batch", "mega_decode.glimmer.layer"):
        monkeypatch.setattr(f"{module}.hardware", lambda device: Hardware((10, 3), 148, 232448))
    draft = SimpleNamespace(config=DFlash2Config(), num_drafts=15, taps=(1, 13, 25, 37, 49))
    embed = torch.empty(0, device="meta")
    weights = ref.Weights(ref.MuseGlimmerTextConfig(), embed, embed, (), embed)
    with pytest.raises(UnsupportedBatch, match="int32"):
        DecodeBatch(weights, 8, 1048576, draft=draft)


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


@pytest.mark.parametrize("width", [3, 9])
@torch.no_grad()
def test_nvfp4_kv_batch_decodes_each_slot_as_alone(checkpoint, width):  # noqa: F811
    """Independent sequences on NVFP4 full-attention layers store and decode each slot's
    history bit for bit as a one-sequence target does."""
    device = current_device()
    weights = hybrid(ref.load_weights(checkpoint, device=device))
    capacity = 40  # Past the 19-token window.
    batch = DecodeBatch(weights, width, capacity, kv="nvfp4")
    assert [op.kv for op in batch.layers.mixed_ops] == ["bf16", "nvfp4"] * 2
    single = ref.Cache.empty(weights.config, capacity, device=device, kv="nvfp4")
    assert all(slot.nbytes == single.nbytes for slot in batch.slots)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(capacity - 4)
    for i, slot in enumerate(batch.slots):
        cache = ref.Cache.empty(weights.config, capacity, device=device, kv="nvfp4")
        solo = Target(weights, cache)
        token = seeds[i : i + 1].clone()
        pos = torch.zeros(1, device=device, dtype=torch.int32)
        for _ in range(capacity - 4):
            token.copy_(solo.step(token, pos).argmax())
            pos.add_(1)
        assert torch.equal(batch.tokens[i : i + 1], token)
        length = capacity - 4
        for j in range(len(weights.layers)):
            _, *stored = slot.layer(j)
            _, *expected = cache.layer(j)
            for actual, want in zip(stored, expected, strict=True):
                for a, w in zip(planes(actual), planes(want), strict=True):
                    assert torch.equal(a[:length].view(torch.uint8), w[:length].view(torch.uint8))


@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
def test_batch_server_builds_slots_in_the_chat_cache_format(monkeypatch, fake_gpu, kv):
    """The server's batch stores what the chat's cache does, whose bytes size its slots."""
    fake_gpu((10, 0))
    config = MuseGlimmerTextConfig(num_hidden_layers=4, head_dim=128, num_key_value_heads=2)
    cache = ref.Cache.empty(config, 512, device="meta", kv=kv)
    loaded = SimpleNamespace(
        stops={42}, tokenizer=None, cache=cache, weights=SimpleNamespace(packed=False, images=None)
    )
    monkeypatch.setattr(driver, "load_chat", lambda *a, **kw: SimpleNamespace(model=loaded))
    factory = Mock()
    monkeypatch.setattr("mega_decode.glimmer.batch.DecodeBatch", factory)
    monkeypatch.setattr(runtime, "Scheduler", Mock())
    free = 3 * cache.nbytes
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 2 * free))
    runtime.profile("glimmer", backend="megakernel", batch_size=3, max_len=512).batch_server()
    assert factory.call_args.kwargs["kv"] == kv
    assert factory.call_args.args[1:] == (3, 512)


@pytest.mark.parametrize("speculative", [False, True])
@torch.no_grad()
def test_shared_width_replay(checkpoint, speculative, tmp_path):  # noqa: F811
    weights = ref.load_weights(checkpoint, device=current_device())
    capacity = 32
    draft = None
    if speculative:
        draft = DFlash(_make_dflash2_dir(tmp_path, weights), weights, capacity, 3)

    wide = DecodeBatch(weights, 4, capacity, draft=draft)
    triple = DecodeBatch(weights, 3, capacity, draft=draft, wider=wide)
    pair = DecodeBatch(weights, 2, capacity, draft=draft, wider=triple)
    isolated = {n: DecodeBatch(weights, n, capacity, draft=draft) for n in (2, 3, 4)}
    for i in range(4):
        for tensor in wide.session_tensors(i, capacity):
            tensor.fill_(torch.nan)
        ids = list(range(3 + i))
        wide.tokens[i] = wide.prefill(i, ids).argmax()
        wide.positions[i] = len(ids)

    def copy_prefix(src: DecodeBatch, dst: DecodeBatch) -> None:
        n = min(len(src.slots), len(dst.slots))
        dst.tokens[:n].copy_(src.tokens[:n])
        dst.positions[:n].copy_(src.positions[:n])
        for i in range(n):
            transfer(src.session_tensors(i, capacity), dst.session_tensors(i, capacity))

    oracle = isolated[4]
    copy_prefix(wide, oracle)
    for batch in (pair, pair.wider, triple.wider, triple, pair):
        # Copy instead of sharing, matching the launch width for identical head reductions.
        expected = isolated[len(batch.slots)]
        if expected is not oracle:
            copy_prefix(oracle, expected)
        expected.advance()
        if expected is not oracle:
            copy_prefix(expected, oracle)
        batch.advance()
        assert batch.readout() == expected.readout()
        assert torch.equal(wide.tokens, oracle.tokens)
        assert torch.equal(wide.positions, oracle.positions)
        for i in range(4):
            actual = wide.session_tensors(i, capacity)
            want = oracle.session_tensors(i, capacity)
            for a, b in zip(actual, want, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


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

    def feed_slot(i: int, length: int, first_token: int) -> None:
        ids = list(range(first_token, first_token + length))
        last = batch.prefill(i, ids)
        expected = prefill.prompt(
            weights,
            solos[i].cache,
            ids,
            0,
            chunk_size=chat.CHUNK,
            taps=(),
            commit=None,
            binding=batch.prefill_binding,
        )
        torch.testing.assert_close(last, expected, rtol=0, atol=0)
        batch.tokens[i] = last.argmax()
        batch.positions[i] = length
        for cache in (batch.slots[i].k, batch.slots[i].v):
            cache[:, length:].fill_(torch.nan)

    for i, length in enumerate(lengths):
        feed_slot(i, length, 11 * i + 1)
    for step in range(4):
        if step == 2:
            lengths[2] = 3
            feed_slot(2, lengths[2], 101)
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


# 64-wide heads commit in PyTorch: the commit kernels take only 128-wide ones.
@pytest.mark.parametrize(
    "quantized_draft,head_dim", [(False, 128), (True, 128), (False, 64)], ids=["bf16", "w4", "d64"]
)
@pytest.mark.parametrize("lengths", [[3, 8, 13], [3, 8, 13, 16]])
@torch.no_grad()
def test_mixed_dflash_at_gb10_grid_limit(
    tmp_path,
    mixed_weights,  # noqa: F811
    quantized_draft,
    head_dim,
    lengths,
):
    """Check every target and DFlash-2 draft row across multiple batch slots."""
    weights = mixed_weights
    device = weights.embed.device
    steps, capacity = 16, 32
    assistant_dir = _make_dflash2_dir(
        tmp_path, weights, quantized=quantized_draft, head_dim=head_dim
    )
    drafts = [DFlash(assistant_dir, weights, capacity, steps) for _ in lengths]
    batch = DecodeBatch(weights, len(lengths), capacity, draft=drafts[0])
    targets = []
    for i, (length, draft) in enumerate(zip(lengths, drafts, strict=True)):
        ids = list(range(10 * i, 10 * i + length))
        last = batch.prefill(i, ids)
        cache = ref.Cache.empty(weights.config, capacity, device=device)
        targets.append(Target(weights, cache, steps, draft.taps))
        logits = prefill.prompt(
            weights,
            cache,
            ids,
            0,
            chunk_size=chat.CHUNK,
            taps=draft.taps,
            commit=prefill.context(draft.weights, draft.cache),
            binding=batch.prefill_binding,
        )
        torch.testing.assert_close(last, logits, rtol=0, atol=0)
        batch.positions[i] = length
        batch.tokens[i] = last.argmax()

    hidden = batch.drafter._hidden(batch.tokens, batch.positions)
    for i, (draft, length) in enumerate(zip(drafts, lengths, strict=True)):
        expected = oracle_hidden(draft, batch.tokens[i], length)
        assert_draft_rows(hidden[i], expected)
        others = [j for j in range(len(lengths)) if j != i]
        cosine = torch.nn.functional.cosine_similarity(
            hidden[others].float(), expected.float(), -1
        )
        assert cosine.min() < 0.999  # the tolerance tells the slots apart
    batch_proposals, q_none = batch.drafter.propose(batch.tokens, batch.positions, GREEDY)
    assert q_none is None
    assert batch_proposals.shape == (len(lengths), steps - 1)
    # Each slot's drafts are the reference walk over its own rows' dense logits.
    raw = ref.linear(hidden.flatten(0, 1), weights.lm_head).view(*hidden.shape[:2], -1)
    selector = batch.drafter.weights.candidate_selector
    for i in range(len(lengths)):
        walk = selector.propose(hidden[i], raw[i], batch.tokens[i])
        assert torch.equal(batch_proposals[i], walk)

    blocks = torch.cat((batch.tokens[:, None], batch_proposals), dim=1)
    hidden = ref.rms_norm(modelopt.embedding(blocks, weights.embed), weights.config.rms_norm_eps)
    features = [
        target.layers(row, batch.tokens.new_tensor([length]))
        for row, length, target in zip(hidden, lengths, targets, strict=True)
    ]
    verified = ref.logits(weights, hidden.flatten(0, 1)).view(len(lengths), steps, -1).argmax(-1)
    replies = []
    for row, guesses in zip(verified.tolist(), batch_proposals.tolist(), strict=True):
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
                torch.testing.assert_close(got[:, :end], want[:, :end], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("quantized_draft", [False, True])
@pytest.mark.parametrize("steps,sampling", [(2, GREEDY), (7, Sampling(1.0)), (16, GREEDY)])
@torch.no_grad()
def test_paired_dflash_replay(tmp_path, monkeypatch, checkpoint, quantized_draft, steps, sampling):  # noqa: F811
    """Compare batched DFlash-2 caches and outputs to solo forwards, including rewind/replace,
    with different accepted counts per slot."""
    device = current_device()
    weights = ref.load_weights(checkpoint, device=device)
    assistant_dir = _make_dflash2_dir(tmp_path, weights, quantized=quantized_draft)
    max_len = 96

    source = DFlash(assistant_dir, weights, max_len, steps)
    untouched = (source.cache.k, source.cache.v, source.context.out)
    for tensor in untouched:
        tensor.fill_(torch.nan)

    solo_targets = [
        Target(
            weights, ref.Cache.empty(weights.config, max_len, device=device), steps, source.taps
        )
        for _ in range(2)
    ]
    solo_drafts = [DFlash(assistant_dir, weights, max_len, steps) for _ in range(2)]

    # Sampled acceptance uniforms of 0 keep slot 0's drafts; 1 rejects slot 1's, whose
    # shortlist puts more mass on each than the target does. Keep the distribution each slot
    # draws its last token from in the replayed graph.
    uniforms = torch.tensor([0.0, 1.0], device=device).view(2, 1, 1)
    residuals = []

    def draw(residual: torch.Tensor) -> torch.Tensor:
        residuals.append(residual)
        return categorical(residual)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "rand_like", lambda x: uniforms.expand_as(x))
        patch.setattr(spec, "categorical", draw)
        batch = DecodeBatch(weights, 2, max_len, draft=source, sampling=sampling)
        residual = residuals[-1] if residuals else None
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            batch.step(sampling)
    graph.instantiate()
    names = _graph_names(graph)
    assert sum("glimmer_layer_target" in name for name in names) == len(weights.layers)
    assert sum("commit_kv" in name for name in names) == 1
    # B200-class GPUs denoise two slots in one launch per assistant layer; elsewhere batches
    # keep the PyTorch denoiser (``layer.draft_fast_path``).
    fused = hardware(device).b200_class
    assert (batch.drafter.layers is not None) == fused
    assert sum("glimmer_layer_draft_batch" in name for name in names) == (
        len(source.weights.layers) if fused else 0
    )
    assert any("grouped_conv" in name for name in names) != fused
    assert any("selector_walk" in name for name in names)

    lengths = [0, 0]

    def feed(i: int, ids: list[int], start: int = 0) -> None:
        last = batch.prefill(i, ids, start)
        expected = prefill.prompt(
            weights,
            solo_targets[i].cache,
            ids,
            start,
            chunk_size=chat.CHUNK,
            taps=source.taps,
            commit=prefill.context(solo_drafts[i].weights, solo_drafts[i].cache),
            binding=batch.prefill_binding,
        )
        torch.testing.assert_close(last, expected, rtol=0, atol=0)
        lengths[i] = start + len(ids)
        batch.positions[i] = lengths[i]
        batch.tokens[i] = last.argmax()

    feed(0, list(range(13)))
    feed(1, list(range(17, 30)))
    batch.advance()  # Discard an idle replay after the first prompt chunk.
    batch.prefill(1, [0] * 13)  # Restore this prefix into a reused slot.
    solo = SimpleNamespace(tokenizer=None, cache=solo_targets[1].cache, drafter=solo_drafts[1])
    server = serve.GlimmerServer(SimpleNamespace(model=solo))
    transfer(server.session_tensors(13), batch.session_tensors(1, 13))
    feed(0, list(range(13, 19)), 13)
    feed(1, list(range(30, 42)), 13)
    for i, start in enumerate(lengths):
        for cache in (batch.slots[i], batch.drafter.cache.slot(i)):
            cache.k[:, start:].fill_(torch.nan)
            cache.v[:, start:].fill_(torch.nan)

    draws, q = batch.drafter.propose(batch.tokens, batch.positions, Sampling(1.0))
    assert draws.shape == (2, steps - 1)
    assert q is not None and q.shape == (2, steps - 1, weights.config.vocab_size)
    torch.testing.assert_close(
        q.sum(-1), torch.ones(2, steps - 1, device=device), rtol=1e-5, atol=1e-5
    )
    assert (q.gather(-1, draws.unsqueeze(-1)) > 0).all()

    hidden = batch.drafter._hidden(batch.tokens, batch.positions)
    for i, (draft, start) in enumerate(zip(solo_drafts, lengths, strict=True)):
        assert_draft_rows(hidden[i], oracle_hidden(draft, batch.tokens[i], start))

    greedy = sampling == GREEDY
    if greedy:
        # Token 1 takes token 0's logit negated and every other word zero, so the target and
        # the drafter's top candidate are the same one of two words: drafts often match, and
        # anchors can give the slots different counts and first words.
        head = weights.lm_head
        assert head.data_ptr() != weights.embed.data_ptr()
        head[1].copy_(-head[0])
        head[2:].zero_()

    def verify(
        i: int, start: int, search: bool, other: int | None = None
    ) -> tuple[list[int], torch.Tensor]:
        """The maximal prefix of slot i's drafts that its solo target's block verifier
        decodes, and that block's taps. A search picks an anchor that accepts a draft in slot 0
        and none in slot 1, whose first word differs from ``other``, without assuming a random
        checkpoint's IDs are portable across GPUs."""
        pos = torch.tensor([start], device=device)
        for candidate in range(64 if search else 1):
            if search:
                batch.tokens[i] = candidate
            guesses, _ = batch.drafter.propose(batch.tokens, batch.positions, GREEDY)
            block = torch.cat((batch.tokens[i : i + 1], guesses[i]))
            logits, taps = solo_targets[i](block, pos)
            verified = logits.argmax(-1).tolist()
            mismatches = (j for j, word in enumerate(guesses[i].tolist()) if word != verified[j])
            count = 1 + next(mismatches, steps - 1)
            if not search or ((count > 1) == (i == 0) and verified[0] != other):
                return verified[:count], taps
        pytest.fail("no anchor gives slot 0 an accepted draft and slot 1 none")

    offsets = torch.arange(steps, device=device)
    for step in range(3 if greedy else 2):
        if step == 2:
            feed(0, [35, 37], 15)  # Rewind into the prompt.
            feed(1, [1, 2, 3])  # Replace just this slot.
        anchors = batch.tokens.tolist()
        if greedy:
            expected, taps = verify(0, lengths[0], step == 0)
            rejected, rejected_taps = verify(1, lengths[1], step == 0, expected[0])
            expected, taps = [expected, rejected], [taps, rejected_taps]
        else:
            # Slot 1's first proposal distribution depends only on its anchor.
            _, q = batch.drafter.propose(batch.tokens, batch.positions, sampling)
            first_q = q[1, 0].clone()
        batch.advance()
        replies = batch.readout()
        if greedy:
            assert replies == expected
        else:
            assert [len(reply) for reply in replies] == [steps, 1]
            # The committed rows of a block over the anchor and the reply are the batch's.
            blocks = [
                [a, *reply[:-1]] + [0] * (steps - len(reply)) for a, reply in zip(anchors, replies)
            ]
            logits, taps = zip(
                *(
                    target(torch.tensor(ids, device=device), torch.tensor([start], device=device))
                    for target, ids, start in zip(solo_targets, blocks, lengths, strict=True)
                )
            )
            # Slot 0 draws from its verifier's bonus row, slot 1 from its first row less q.
            p = [probabilities(row.float(), *sampling) for row in logits]
            want = torch.stack((p[0][-1], (p[1][0] - first_q).clamp_min(0)))
            torch.testing.assert_close(residual[:, 0], want, rtol=2e-2, atol=1e-5)
        for i, (start, reply) in enumerate(zip(lengths, replies, strict=True)):
            pos = torch.tensor([start], device=device)
            solo_drafts[i].commit(taps[i], pos + offsets, last=pos.new_tensor(len(reply) - 1))
            lengths[i] = start + len(reply)
        assert batch.positions.tolist() == lengths
        assert batch.tokens.tolist() == [row[-1] for row in replies]
    # Rejected rows, the rewind and the replaced slot left each slot its solo history.
    for i, end in enumerate(lengths):
        for actual, want in (
            (batch.slots[i], solo_targets[i].cache),
            (batch.drafter.cache.slot(i), solo_drafts[i].cache),
        ):
            for got, ref_kv in ((actual.k, want.k), (actual.v, want.v)):
                torch.testing.assert_close(got[:, :end], ref_kv[:, :end], rtol=1e-2, atol=1e-2)
    hidden = batch.drafter._hidden(batch.tokens, batch.positions)
    for i, (draft, start) in enumerate(zip(solo_drafts, lengths, strict=True)):
        assert_draft_rows(hidden[i], oracle_hidden(draft, batch.tokens[i], start))

    assert all(tensor.isnan().all() for tensor in untouched)


@pytest.mark.usefixtures("requires_b200", "release_cuda_memory")
@pytest.mark.parametrize("quantized_head", [True, False])
@pytest.mark.parametrize("steps", [7, 16])
@torch.no_grad()
def test_fused_head_replays_the_dense_selector_per_slot(tmp_path, quantized_head, steps):
    """Slots at unequal positions share one top-16 head launch and one selector launch, and
    follow the reference walk over their own dense logits within the selector's contract,
    also after one slot is replaced."""
    torch.manual_seed(43)
    width, max_len = 3, 64
    solo = full_head_draft(tmp_path, max_len, steps, quantized_head=quantized_head)
    drafter = BatchDFlash(solo, width, max_len)
    assert drafter.head is not None and drafter.head.selector is not solo.head.selector
    device, config = solo.embed.device, solo.config
    selector = drafter.weights.candidate_selector
    sampling = Sampling(1.25)
    anchors = torch.zeros(width, device=device, dtype=torch.long)
    positions = torch.zeros(width, device=device, dtype=torch.int32)

    def dense(hidden: torch.Tensor) -> torch.Tensor:
        if not quantized_head:
            return ref.linear(hidden.flatten(0, 1), solo.lm_head).view(*hidden.shape[:2], -1)
        # The dense head takes a whole block of mask rows.
        rows = torch.nn.functional.pad(hidden, (0, 0, 0, 16 - steps))
        return torch.stack([solo.vocab(block)[: steps - 1] for block in rows])

    def step():
        hidden = drafter._hidden(anchors, positions)
        greedy, _ = drafter.propose(anchors, positions, GREEDY)
        return hidden, dense(hidden), greedy, drafter.propose(anchors, positions, sampling)

    def prefill(slot: int, length: int) -> None:
        cache = drafter.cache.slot(slot)
        cache.k.fill_(torch.nan)
        cache.v.fill_(torch.nan)
        features = torch.randn(
            length, len(solo.taps), config.hidden_size, dtype=torch.bfloat16, device=device
        )
        prefill_context(drafter.weights, cache, features, torch.arange(length, device=device))
        positions[slot] = length
        anchors[slot] = length % 16

    captured = capture(step, reps=1, device=device)
    hidden, raw, greedy, (draws, q) = captured.output
    assert hidden.shape == (width, steps - 1, config.hidden_size)
    for slot, length in enumerate((1, 22, 37)):
        prefill(slot, length)
    for replaced in (None, 1):
        if replaced is not None:
            prefill(replaced, 5)
        captured.graph.replay()
        assert torch.isfinite(hidden).all()
        assert_head_matches_selector(
            drafter.head, selector, hidden, raw, anchors, greedy, (draws, q), sampling
        )

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        drafter.propose(anchors, positions, GREEDY)
    graph.instantiate()
    names = _graph_names(graph)
    assert sum("draft_selector_greedy" in name for name in names) == 1
    # 18 or 45 draft rows: the head's 32-row kernel, or two waves of its 64-row one.
    sms = hardware(device).sms
    head = f"{sms}_n32" if steps == 7 else f"{min(2 * sms, 320)}_n64"
    heads = [name for name in names if "glimmer_head" in name]
    assert len(heads) == quantized_head
    assert all(name.startswith(f"glimmer_head_w4a16_top16_{head}_kernel") for name in heads)
    assert not any("selector_walk" in name for name in names)


@pytest.mark.usefixtures("requires_b200", "seed_torch", "release_cuda_memory")
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "w4a16"])
@torch.no_grad()
def test_pinned_shape_drafters_denoise_on_the_fixed_grid(monkeypatch, record_compiles, quantized):
    """At the pinned assistant's shapes a solo drafter and a three-slot batch denoise on the
    B200 schedules, one listed launch per layer, and their replayed graphs follow the PyTorch
    denoiser on the same histories: short, past the 512-key split, rewound and replaced."""
    device = current_device()
    config = DFlash2Config(
        num_hidden_layers=2, vocab_size=64, mask_token_id=1, target_layer_ids=(0,)
    )
    state = make_dflash2_state(config, device=device, quantized=quantized)
    assistant = dflash.dflash2_weights_from_state_dict(config, state, quantized=quantized)
    monkeypatch.setattr(DFlash2Config, "from_pretrained", lambda _: config)
    monkeypatch.setattr(dflash, "load_dflash2_weights", lambda *_, **__: assistant)
    target = ref.MuseGlimmerTextConfig(num_hidden_layers=2, vocab_size=config.vocab_size)
    with torch.device(device):
        embed = torch.randn(config.vocab_size, config.hidden_size, dtype=torch.bfloat16)
        norm = torch.ones(config.hidden_size, dtype=torch.bfloat16)
    capacity, width = 1024, 3
    solo = DFlash(Path(), ref.Weights(target, embed, embed, (), norm), capacity, 16)
    batch = BatchDFlash(solo, width, capacity)
    assert isinstance(solo.layers.op, W4DraftKernel if quantized else DraftKernel)
    assert isinstance(batch.layers.op, W4DraftKernel if quantized else BatchDraftKernel)
    assert batch.layers.op.fixed_tokens == 16 * width
    listed = set(solo.layers.kernels()) | set(batch.layers.kernels())
    assert len(listed) == 2 and set(solo.layers.kernels()) <= set(solo.kernels())
    compiled = record_compiles(layer)

    def oracle(drafter: DFlash | BatchDFlash, *args: torch.Tensor) -> torch.Tensor:
        # The same drafter, history and inputs through ``denoise_blocks``.
        layers, drafter.layers = drafter.layers, None
        try:
            return drafter._hidden(*args).clone()
        finally:
            drafter.layers = layers

    def captured(step) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        step()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            out = step()
        graph.instantiate()
        launches = _graph_names(graph)
        assert sum("glimmer_layer_draft" in name for name in launches) == len(assistant.layers)
        assert not any("grouped_conv" in name or "sliding_attn" in name for name in launches)
        return graph, out

    anchor = torch.zeros(1, device=device, dtype=torch.long)
    pos = torch.zeros(1, device=device, dtype=torch.long)
    anchors = torch.zeros(width, device=device, dtype=torch.long)
    positions = torch.zeros(width, device=device, dtype=torch.int32)
    graphs = (
        captured(lambda: solo._hidden(anchor, pos)),
        captured(lambda: batch._hidden(anchors, positions)),
    )
    assert compiled == listed

    slots = [batch.cache.slot(i) for i in range(width)]
    for step, starts in enumerate(((1, 600, 37), (600, 5, 38), (16, 601, 5))):
        # Slot 0 and the solo drafter share a history and an anchor.
        for slot, (cache, length) in enumerate(zip(slots, starts, strict=True)):
            for tensor in (cache.k, cache.v):
                tensor.fill_(torch.nan)
            features = torch.randn(
                length, 1, config.hidden_size, dtype=torch.bfloat16, device=device
            )
            prefill_context(assistant, cache, features, torch.arange(length, device=device))
            positions[slot] = length
            anchors[slot] = 2 + step + slot
        solo.cache.k.copy_(slots[0].k)
        solo.cache.v.copy_(slots[0].v)
        pos.fill_(starts[0])
        anchor.fill_(2 + step)
        expected = oracle(solo, anchor, pos), oracle(batch, anchors, positions)
        # The oracle left its noise rows behind: each kernel must write its own.
        for cache, length in ((solo.cache, starts[0]), *zip(slots, starts, strict=True)):
            for tensor in (cache.k, cache.v):
                tensor[:, length:].fill_(torch.nan)
        for (graph, out), want in zip(graphs, expected, strict=True):
            graph.replay()
            assert torch.isfinite(out).all()
            assert_draft_rows(out, want)
        assert_draft_rows(graphs[1][1][0], graphs[0][1])


@torch.no_grad()
def test_batch_with_nvfp4_embed_tokens(tmp_path, checkpoint):  # noqa: F811
    """DecodeBatch and BatchDFlash handle NVFP4 embed_tokens cleanly inside CUDA graphs."""
    device = current_device()
    base = ref.load_weights(checkpoint, device=device)
    v, h = base.embed.shape
    nvfp4_embed = modelopt.NVFP4(
        torch.randint(256, (v, h // 2), dtype=torch.uint8, device=device),
        (torch.rand((v, h // 16), device=device) * 0.5 + 0.05).to(torch.float8_e4m3fn),
        torch.tensor(0.02, dtype=torch.float32, device=device),
    )
    weights = replace(base, embed=nvfp4_embed)
    assistant_dir = _make_dflash2_dir(tmp_path, weights, quantized=True)
    source = DFlash(assistant_dir, weights, 64, 8)
    batch = DecodeBatch(weights, 2, 64, draft=source)
    for i, ids in enumerate(([1, 2, 3, 4], [5, 6, 7, 8, 9])):
        last = batch.prefill(i, ids)
        batch.positions[i] = len(ids)
        batch.tokens[i] = last.argmax()
    batch.advance(2)
    replies = batch.readout()
    assert len(replies) == 2 and all(1 <= len(r) <= 8 for r in replies)
    assert all(0 <= t < v for r in replies for t in r)


def build_scheduler(
    model_dir: Path, options: driver.ChatOptions, *, device: torch.device, paged: bool
) -> Scheduler:
    """One prepared solo chat and a two-slot batch sharing its weights, not its histories."""
    with dynamic_kv(device) if paged else nullcontext() as pool:
        model = chat.load_chat_model(model_dir, options, device=device)
        solo = driver.Chat(model)
        driver.prepare(solo, GREEDY)
        server = serve.GlimmerServer(solo, GREEDY)
        if paged:
            pool.reset(server.session_tensors(64))
        assert model.cache.kv_format == options.kv_cache
        batch = DecodeBatch(
            model.weights, 2, options.max_len, draft=model.drafter, kv=options.kv_cache
        )
        return Scheduler(batch, set(), GREEDY, solo=solo, solo_prefix=server.session_tensors)


@pytest.mark.parametrize("heads,block", [(8, 64), (6, 16)])
def test_nonstandard_draft_stays_fully_backed(requires_cuda, heads, block):
    # Wide noise blocks can write beyond the growth margin. A token straddling
    # two pages cannot be split into a shared head and private tail.
    config = DFlash2Config(
        num_hidden_layers=1, num_attention_heads=24, num_key_value_heads=heads, block_size=block
    )
    config.validate()
    device = current_device()
    length = 8192 + block - 16
    with dynamic_kv(device) as pool:
        cache = ref.Cache.empty(config, length, device=device)
        assert pool.footprint([cache.k, cache.v], 2048) == cache.k.nbytes + cache.v.nbytes
        assert pool.page_bytes(cache.k) is None
        cache.k[0, 960:1025].fill_(1)
        assert (cache.k[0, 1024] == 1).all()


@pytest.mark.parametrize(
    "kv,steps,block", [("bf16", 16, 16), ("nvfp4", 16, 16), ("bf16", 8, 16), ("bf16", 16, 32)]
)
@torch.no_grad()
def test_paged_scheduler_replies_as_the_unpaged_one(checkpoint, monkeypatch, kv, steps, block):  # noqa: F811
    """On dynamic pages, a solo reply handed to a batch slot, a history resumed from that slot
    and a prompt that extends another's shared checkpoint emit the unpaged scheduler's tokens.
    Each NVFP4 code row shares its first complete page; the sub-page scales stay private."""
    if block != 16:
        assistant = checkpoint / "assistant"
        config = DFlash2Config.from_pretrained(assistant)
        save_dflash2_checkpoint(assistant, replace(config, block_size=block))
    chunk = 2048
    monkeypatch.setattr(chat, "CHUNK", chunk)  # Match prefill boundaries, paged or not.
    # Which checkpoints may store NVFP4 is kv_format's test; this one tests the pages.
    monkeypatch.setattr(chat, "kv_format", lambda _, kv_cache: kv_cache)
    device = current_device()
    if hardware(device).tcgen05:
        # Do not let an unavailable FA4 installation hide a paged-KV regression.
        assert prefill.flash_attention(device) is not None
    # Two 128-wide heads occupy 128 bytes per NVFP4 code row, 16 bytes per scale row.
    max_len = (4 if kv == "nvfp4" else 2) * CHECKPOINT
    # Keep a private tail on every shared target plane, not just the scales.
    split = max_len // 2 + chunk
    monkeypatch.setattr("mega_decode.megakernel.scheduler.CHECKPOINT", split)
    options = driver.ChatOptions(
        "megakernel-spec", max_len=max_len, verify_tokens=steps, kv_cache=kv
    )
    # Hand off and resume after both target and draft have expired whole pages.
    first_prompt = [20 + i % 200 for i in range(CHECKPOINT + 40)]
    second_prompt = list(range(100, 130))
    long_prompt = [3 + i % 200 for i in range(split + 20)]
    sibling = long_prompt[:split] + list(range(9, 29))

    def replies(paged: bool) -> list[driver.Reply]:
        scheduler = build_scheduler(checkpoint, options, device=device, paged=paged)
        second = []

        def admit(tokens: list[int], elapsed: float) -> None:
            if len(tokens) >= 8 and not second:  # hands the solo reply to a batch slot
                second.append(scheduler.submit(second_prompt, 40, lambda *_: None))

        with closing(scheduler):
            first = scheduler.submit(first_prompt, 40, admit).result(timeout=120)
            resumed = first_prompt + first.tokens + [7, 8]
            results = [
                first,
                second[0].result(timeout=120),
                *(
                    scheduler.submit(ids, 16, lambda *_: None).result(timeout=300)
                    for ids in (resumed, long_prompt, sibling)
                ),
            ]
        if paged:
            fork = next(h for h in scheduler.histories.saved if h.ids == sibling[:split])
            shared = [p for p in fork.state if isinstance(p, SharedPrefix)]
            # The 19- and 24-token windows fit entirely in the partial page.
            # Only the single full-attention layer still needs complete pages.
            expected = [torch.bfloat16] * 2
            counts = [2, 2] if kv == "bf16" else [0, 0, 1, 1]
            if kv == "nvfp4":
                expected.extend([torch.uint8] * 2)
            if block == 16:
                expected.extend([torch.bfloat16] * 2)  # DFlash K and V
                counts.extend([0, 0])
            else:
                # Dense draft plus one full layer and three sliding tails, K and V.
                assert fork.nbytes == (2 * split + 3 * chunk) * 1024
            assert [p.pages.dtype for p in shared] == expected
            assert [len(p.pages.pages) for p in shared] == counts
            assert all(p.tail.size(p.axis) == chunk for p in shared)
        return results

    unpaged, paged = replies(False), replies(True)
    assert [reply.tokens for reply in paged] == [reply.tokens for reply in unpaged]
    fed = [reply.prompt_tokens for reply in paged]
    assert fed[:4] == [reply.prompt_tokens for reply in unpaged[:4]]
    assert fed[2] == 3  # the refed anchor and the two new tokens
    assert fed[4] == 20 and unpaged[4].prompt_tokens == len(sibling)
