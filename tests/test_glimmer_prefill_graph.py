"""The same per-slot graph must serve every start and live count."""

import weakref
from dataclasses import replace
from threading import get_ident

import pytest
import torch

from mega_decode.glimmer import (
    batch,
    chat,
    modelopt,
    prefill,
    prefill_gemm,
    prefill_kv,
    prefill_rows,
    ref,
    vision,
)
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import device
from mega_decode.megakernel import vision as shared_vision
from mega_decode.megakernel.dynamic import dynamic_kv, mark_append_only
from mega_decode.megakernel.kv_cache import planes

from .glimmer_prefill_support import exact, glimmer_models
from .test_glimmer_chat import checkpoint  # noqa: F401

pytestmark = pytest.mark.usefixtures("requires_blackwell")


def test_slot_releases_capture_workspace(seed_torch):
    weights, draft = glimmer_models(False)
    gpu = weights.embed.device
    binding = prefill.for_serving(weights, draft)
    assert prefill.for_serving(weights, draft) is binding
    cache = ref.Cache.empty(weights.config, 64, device=gpu)
    assistant = ref.Cache.empty(draft.config, 64, device=gpu)
    slot = binding.capture(cache, assistant)
    assert slot.graph is not None
    tensors = [weakref.ref(t) for t in (binding.meta, binding.features, slot.logits)]
    del slot, binding
    assert all(t() is None for t in tensors)  # No cyclic GC needed for teardown.


def _planes(*caches):
    return tuple(t.view(torch.uint8) for c in caches for t in c.session_views(c.max_len))


@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "nvfp4"])
@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
@torch.no_grad()
def test_slot_replays_suffixes_and_rewinds(seed_torch, record_compiles, quantized, kv):
    weights, draft = glimmer_models(quantized)
    gpu = weights.embed.device
    binding = prefill.bind(weights, draft, kv=kv)
    start = weights.config.sliding_window + 33
    capacity = start + prefill.CAPACITY + 7
    target = ref.Cache.empty(weights.config, capacity, device=gpu, kv=kv)
    assistant = ref.Cache.empty(draft.config, capacity, device=gpu)
    views = _planes(target, assistant)
    for t in views:
        t.fill_(255)
    inventory = set(binding.kernels())
    observed = record_compiles(prefill_gemm, prefill_rows, prefill_kv)
    slot = binding.capture(target, assistant)
    assert slot.graph is not None
    assert observed == inventory
    assert all((plane == 255).all() for plane in views)  # zero-live priming
    ids = [i % 256 for i in range(capacity)]
    slot.prefill(target, ids[:start], draft_cache=assistant)
    commit = prefill.context(draft, assistant)
    whole = None
    for live in (2048, 1, 15, 16, 17, 169, 512, 1024, 2047):
        end = start + live
        suffix = ids[start:end]
        for t in views:
            t[:, start:].fill_(255)
        binding.begin(start, live)
        binding.ids[:live].copy_(torch.tensor(suffix, dtype=torch.int32))
        expected = prefill.chunk(
            weights, target, binding.ids, binding.chunk, binding.taps, commit, binding.bound
        )
        assert expected.isfinite().all()
        taps = binding.features[:live].clone()
        assert torch.equal(taps[:, 0], taps[:, 1])
        saved = [v.clone() for v in views]
        if whole is None:
            whole = saved
        for got, full in zip(saved, whole, strict=True):
            assert torch.equal(got[:, :end], full[:, :end])
            assert (got[:, end:] == 255).all()
        observed.clear()
        for _ in range(2):
            for t in views:
                t[:, start:].fill_(255)
            binding.ids.fill_(-1)
            for t in (binding.x, binding.y, binding.proj, binding.features):
                t.fill_(torch.nan)
            got = slot.prefill(target, suffix, start, draft_cache=assistant)
            assert not observed
            assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
            exact(binding.features[:live], taps)
            for plane, want in zip(views, saved, strict=True):
                assert torch.equal(plane, want)
        before = got.clone()
        slot.prefill(target, [121], start, draft_cache=assistant)
        assert torch.equal(got, before)


@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "nvfp4"])
@pytest.mark.parametrize("captured", [True, False])
@torch.no_grad()
def test_image_rows_run_the_recorded_kernels(
    seed_torch, record_compiles, monkeypatch, tmp_path, quantized, captured
):
    """An image whose features are some tokens' normalized embeddings is, bit for bit, those
    tokens: alone in a chunk, across chunks, between text, and after a resume inside it."""
    weights, draft = glimmer_models(quantized)
    gpu = weights.embed.device
    images = vision.Images(tmp_path, gpu)
    weights = replace(weights, images=images)
    tokens = [i % 251 for i in range(5000)]
    table = modelopt.embedding(torch.tensor(tokens, device=gpu), weights.embed)
    features = ref.rms_norm(table, weights.config.rms_norm_eps).cpu()
    ids = tokens.copy()
    spans = [(20, 1500), (1500, 3000), (4100, 4999)]
    opened = [
        shared_vision.Image(i, b - a, (), None, None, features[a:b])
        for i, (a, b) in enumerate(spans)
    ]
    for image, (a, b) in zip(opened, spans, strict=True):
        images._live[image.number] = image
        ids[a:b] = image.ids
    binding = prefill.bind(weights, draft)
    if not captured:
        monkeypatch.setattr(prefill.Binding, "capturable", False)
    caches = []
    for prompt in (tokens, ids):
        target = ref.Cache.empty(weights.config, len(ids), device=gpu)
        assistant = ref.Cache.empty(draft.config, len(ids), device=gpu)
        slot = binding.capture(target, assistant)
        assert (slot.graph is not None) == captured
        observed = record_compiles(prefill_gemm, prefill_rows, prefill_kv)
        whole = slot.prefill(target, prompt, draft_cache=assistant)
        views = [view.clone() for view in _planes(target, assistant)]
        resumed = slot.prefill(target, prompt[2000:], 2000, draft_cache=assistant)
        assert not (captured and observed)
        caches.append([whole.view(torch.uint8), resumed.view(torch.uint8), *views])
    for text, image in zip(*caches, strict=True):
        assert torch.equal(text, image)


def assert_history(got: ref.Cache, want: ref.Cache, config, start: int, end: int) -> None:
    """Compare the rows a query at ``start`` can read. Dynamic pages release older sliding rows."""
    for i, kind in enumerate(config.layer_types):
        first = max(0, start - config.sliding_window) if kind == "sliding_attention" else 0
        for a, b in zip(got.layer(i)[1:], want.layer(i)[1:], strict=True):
            for x, y in zip(planes(a), planes(b), strict=True):
                assert torch.equal(x[first:end].view(torch.uint8), y[first:end].view(torch.uint8))


@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
@torch.no_grad()
def test_slot_survives_move_and_shared_prefix_restore(seed_torch, kv):
    weights, draft = glimmer_models(True)
    gpu = weights.embed.device
    # Include complete pages of NVFP4 codes as well as a partial private page.
    start, capacity = 16384 + 17, 32768
    ids = [i % 256 for i in range(start + 32)]
    binding = prefill.bind(weights, draft, kv=kv)
    target = ref.Cache.empty(weights.config, capacity, device=gpu, kv=kv)
    assistant = ref.Cache.empty(draft.config, capacity, device=gpu)
    control = binding.capture(target, assistant)
    control.prefill(target, ids[:start], draft_cache=assistant)
    with dynamic_kv(gpu) as pool:
        caches = ref.Cache.empty(weights.config, capacity, sequences=2, device=gpu, kv=kv)
        drafts = ref.Cache.empty(draft.config, capacity, sequences=2, device=gpu)
        mark_append_only(caches.session_views(capacity))
        slots = [binding.capture(caches.slot(i), drafts.slot(i)) for i in (0, 1)]
        assert all(slot.graph is not None for slot in slots)

        def views(slot, n):
            return [*slot.cache.session_views(n), *slot.draft_cache.session_views(n)]

        a, b = slots
        pool.ensure(views(a, start))
        a.prefill(a.cache, ids[:start], draft_cache=a.draft_cache)
        for src, dst in pool.move(list(zip(views(a, start), views(b, start), strict=True))):
            dst.copy_(src)
        for slot in slots:
            pool.ensure(views(slot, start + 32))
        pairs = list(zip(views(b, start), views(a, start), strict=True))
        spans = [(pool.plan(src, shared=True), src, dst) for src, dst in pairs]
        pool.publish([span for span, _, _ in spans if span])
        shared = [(span.copy_tail(src), dst) for span, src, dst in spans if span]
        assert shared and all(prefix.pages.pages and prefix.tail.numel() for prefix, _ in shared)
        assert pool.restore_many([prefix.binding(dst) for prefix, dst in shared])
        for prefix, dst in shared:
            prefix.restore_tail(dst)
        for span, src, dst in spans:
            if span is None:
                dst.copy_(src)
        for i, slot in enumerate(slots):
            suffix = ids[start + i : start + 15 + i * 3]
            actual = slot.prefill(slot.cache, suffix, start, draft_cache=slot.draft_cache)
            expected = control.prefill(target, suffix, start, draft_cache=assistant)
            assert torch.equal(actual, expected)
            n = start + len(suffix)
            assert_history(slot.cache, target, weights.config, start, n)
            assert_history(slot.draft_cache, assistant, draft.config, start, n)
        pool.reset(views(a, 64))
        assert torch.equal(
            a.prefill(a.cache, [7], draft_cache=a.draft_cache),
            control.prefill(target, [7], draft_cache=assistant),
        )


@torch.no_grad()
def test_slot_rejects_stale_or_foreign_storage_and_extra_allocations(seed_torch):
    weights, _ = glimmer_models(False)
    binding = prefill.bind(weights, None)
    gpu = weights.embed.device
    cache = ref.Cache.empty(weights.config, 17, device=gpu)
    other = ref.Cache.empty(weights.config, 17, device=gpu)
    slot = binding.capture(cache, None)
    assert slot.graph is not None
    with pytest.raises(ValueError, match="foreign"):
        slot.prefill(other, [1])
    with binding.submitting, pytest.raises(RuntimeError, match="concurrent"):
        slot.prefill(cache, [1])
    with pytest.raises(ValueError, match="matching Glimmer draft cache"):
        binding.capture(cache, other)
    for ids, start in (([], 0), ([0], -1), ([0, 1], 16)):
        with pytest.raises(ValueError, match="nonempty"):
            slot.prefill(cache, ids, start)
    # One non-contiguous weight needs actual-M F.linear, not F.linear
    # traced on the padded activation even if all other hooks can bind.
    first, second = weights.layers
    custom = replace(first, v=first.v.T.contiguous().T)
    model = replace(weights, layers=(custom, second))
    fallback = prefill.bind(model, None).capture(other, None)
    assert fallback.graph is None
    with pytest.raises(ValueError, match="foreign"):
        fallback.prefill(cache, [1])
    ids = torch.tensor([1], device=gpu)
    expected, _ = ref.forward_tokens(model, cache, ids, 0, last_only=True, eager=True)
    actual = fallback.prefill(other, [1])
    assert (actual - expected[0]).norm() <= 0.05 * expected.norm()
    cache.k.set_(other.k)
    with pytest.raises(ValueError, match="stale"):
        slot.prefill(cache, [1])

    embed = binding.bound.embed

    def unexpected(*args):
        torch.empty(1, device=gpu)
        return embed(*args)

    binding.bound = replace(binding.bound, embed=unexpected)
    with pytest.raises(RuntimeError, match="CUDA allocations"):
        binding.capture(other, None)


@torch.no_grad()
def test_load_thread_captures_solo_and_batch_once(
    checkpoint,  # noqa: F811
    seed_torch,
    monkeypatch,
    record_compiles,
    triton_compiles,
):
    weights, _ = glimmer_models(True)
    gpu = weights.embed.device
    monkeypatch.setattr(ref, "load_weights", lambda *args, **kwargs: weights)
    main = get_ident()
    capture = device.capture_graph
    captures = []

    def on_load(*args):
        assert get_ident() == main
        graph, result = capture(*args)
        captures.append(graph)
        return graph, result

    monkeypatch.setattr(device, "capture_graph", on_load)
    model = chat.load_chat_model(
        checkpoint, driver.ChatOptions("megakernel", max_len=128), device=gpu
    )
    model.warm_prefill()
    wide = batch.DecodeBatch(model.weights, 2, 128)
    narrow = batch.DecodeBatch(model.weights, 1, 128, wider=wide)
    assert narrow.prefill_slots[0] is wide.prefill_slots[0]
    a, b = wide.prefill_slots
    assert a.binding is b.binding is model.prefill_slot.binding
    graphs = {a.graph, b.graph, model.prefill_slot.graph}
    assert len(graphs) == 3 and graphs.issubset(captures)
    calls = record_compiles(prefill_gemm, prefill_rows, prefill_kv)
    triton_compiles.clear()
    captures.clear()
    ids = [5, 11, 22]
    first = model.prefill(ids, 0)
    assert torch.equal(narrow.prefill(0, ids), first)
    different = wide.prefill(1, ids[::-1])
    assert not torch.equal(different, first)
    assert torch.equal(model.prefill(ids[::-1], 0), different)
    assert torch.equal(wide.prefill(1, ids), first)
    assert not captures and not calls and not triton_compiles
    model.cache = wide.slots[0]
    with pytest.raises(ValueError, match="foreign"):
        model.prefill(ids, 0)
