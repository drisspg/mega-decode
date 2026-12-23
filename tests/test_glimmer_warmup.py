"""Glimmer warm-up: no Triton or FA4 compilation for a new prompt length afterwards, and no write
through a dynamic page it has not reserved."""

import sys
import weakref
from dataclasses import replace
from functools import cache
from threading import get_ident

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.glimmer import (
    chat,
    dflash,
    modelopt,
    prefill,
    prefill_gemm,
    ref,
    serve,
    spark_gemm,
)
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dynamic import dynamic_kv
from mega_decode.megakernel.paging import checked

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_dflash import save_dflash2_checkpoint
from .test_glimmer_layer import _nvfp4_matrix
from .test_glimmer_target_batch import config, spark_model, w4_layer


def test_fa4_loads_before_the_prefill_worker(checkpoint, monkeypatch, requires_blackwell):  # noqa: F811
    device = current_device()
    assert prefill.flash_attention(device) is not None
    from flash_attn.cute.interface import _flash_attn_fwd

    main = get_ident()
    launches = set()
    load = prefill._load_fa4.__wrapped__

    @cache
    def on_main(*args):
        assert get_ident() == main, "FA4 imported on the prefill worker"
        return load(*args)

    class ColdCache(dict):
        def __setitem__(self, key, value):
            # Both a fresh compile and a disk load populate this cache.
            assert get_ident() == main, "FA4 kernel prepared on the prefill worker"
            super().__setitem__(key, value)

        def __getitem__(self, key):
            launches.add(get_ident())
            return super().__getitem__(key)

    monkeypatch.setattr(prefill, "_load_fa4", on_main)
    kernels = ColdCache()
    monkeypatch.setattr(_flash_attn_fwd.compile_cache, "cache", kernels)
    # The tiny model does not have the production vocabulary head that opts in.
    monkeypatch.setattr(chat.GlimmerChatModel, "independent_prefill", True)
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=16)
    model = chat.load_chat_model(checkpoint, options, device=device)
    driver.prepare(driver.Chat(model), driver.GREEDY)
    assert len(kernels) == 2
    assert launches - {main}


def test_prefill_reuses_warm_kernels(
    checkpoint,  # noqa: F811
    monkeypatch,
    triton_compiles,
    record_compiles,
):
    monkeypatch.setattr(chat, "CHUNK", 64)
    assistant = checkpoint / "assistant"
    save_dflash2_checkpoint(
        assistant, dflash.DFlash2Config.from_pretrained(assistant), quantized=True
    )
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=16)
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))

    # Exercise both W4A4 target and W4A16 context projections in one prefill.
    weights = model.weights
    first, *rest = weights.layers
    down = _nvfp4_matrix(*first.down_proj.shape, device=model.device, input_scale=0.05)
    model.weights = replace(
        weights,
        embed=_nvfp4_matrix(*weights.embed.shape, device=model.device),
        layers=(replace(first, down_proj=down), *rest),
    )
    binding = prefill.for_serving(model.weights, model.drafter.weights)
    model.target.prefill_binding = binding
    model.prefill_slot = binding.capture(model.cache, model.drafter.cache, chunk_size=chat.CHUNK)
    # Other tests may already have run these shapes. The hook counts disk hits too.
    for kernel in (modelopt._nvfp4_embedding, modelopt._quantize_nvfp4, modelopt._w4a16):
        kernel.device_caches.clear()
    # The warm-up must reach its inventory, but no decode compiler.
    calls = model.backend.kernels()
    expected = set(binding.kernels()) if binding is not None else set()
    assert expected.issubset(calls)
    observed = record_compiles(*(sys.modules[fn.__module__] for fn, *_ in calls))
    model.warm_prefill()
    assert observed == expected
    # This fixture has a BF16 vocabulary head. Only the fallback needs Triton.
    fallback = binding is None or binding.projections is None
    assert bool(triton_compiles["_w4a16"]) == fallback
    misses = {fn: fn.cache_info().misses for fn, *_ in expected}
    triton_compiles.clear()
    loaded = {}
    if prefill.flash_attention(model.device) is not None:
        from flash_attn.cute.interface import _flash_attn_fwd

        loaded = _flash_attn_fwd.compile_cache.cache
    warmed = set(loaded)
    for start, rows in ((0, 64), (0, 53), (53, 15), (68, 16), (84, 1)):
        model.prefill(list(range(rows)), start)
        if binding.ops is not prefill.KERNELS:
            assert binding.meta.tolist() == [start, rows]
            if binding.projections is not None:
                assert binding.projections.live.tolist() == [rows]
            if binding.ops.attention is not None:
                assert binding.cu_q.tolist() == [0, rows]
                assert binding.cu_k.tolist() == [0, start + rows]
        assert not triton_compiles, (start, rows, triton_compiles)
        assert all(fn.cache_info().misses == count for fn, count in misses.items())
        assert set(loaded) == warmed


@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
def test_paged_warm_up_reserves_every_position_it_writes(checkpoint, monkeypatch, kv):  # noqa: F811
    """Dynamic KV pages back each slot's first 64 positions until the scheduler grows them,
    but warm-up feeds a whole prefill chunk and a resume past it. With the published
    assistants' 8 x 128 BF16 KV heads a page holds 1,024 positions, so the drafter's later
    rows (and, with ``kv="nvfp4"``, the target's code and scale planes) must be writable before
    each chunk is fed."""
    monkeypatch.setattr(chat, "CHUNK", 2048)
    # Which checkpoints may store NVFP4 is kv_format's test; this one tests the pages.
    monkeypatch.setattr(chat, "kv_format", lambda _, kv_cache: kv_cache)
    assistant = checkpoint / "assistant"
    published = replace(
        dflash.DFlash2Config.from_pretrained(assistant),
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    save_dflash2_checkpoint(assistant, published)
    device = current_device()
    options = driver.ChatOptions("megakernel-spec", max_len=4096, verify_tokens=16, kv_cache=kv)
    with dynamic_kv(device) as pool:
        model = chat.load_chat_model(checkpoint, options, device=device)
        assert model.cache.kv_format == kv
        assert model.drafter.cache.k.shape[-2:] == (8, 128)
        views = list(serve.session_views(model.cache, model.drafter.cache, model.max_len))
        fed, feed = [], prefill.Slot.prefill

        def writable(t: torch.Tensor, position: int) -> bool:
            access = checked(cu.cuMemGetAccess(pool.prop.location, t[position].data_ptr()))
            return access == cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        def check_writable(slot, cache, ids, start, *, draft_cache, reserve=None):
            end = start + len(ids)
            for view in views:
                for layer in view:
                    step = max(1, pool.size // layer[0].nbytes)
                    positions = {*range(start, end, step), end - 1}
                    assert all(writable(layer, p) for p in positions), (tuple(layer.shape), start)
            fed.append(end)
            return feed(slot, cache, ids, start, draft_cache=draft_cache, reserve=reserve)

        monkeypatch.setattr(prefill.Slot, "prefill", check_writable)
        model.warm_prefill()
    assert max(fed) == chat.CHUNK + 16


@torch.no_grad()
def test_spark_bf16_mlp(requires_gb10, monkeypatch):
    torch.manual_seed(44)
    _, _, weights = spark_model("bf16")
    binding = prefill.bind(weights, None)
    layer = weights.layers[0]
    project = spark_gemm._gate_or_up
    launches = []

    def record(x, weight):
        launches.append(weight.data_ptr())
        return project(x, weight)

    monkeypatch.setattr(spark_gemm, "_gate_or_up", record)
    for rows in (prefill.CAPACITY, 273):
        x = weights.embed.new_empty((rows, weights.config.hidden_size)).normal_()
        actual = binding.begin(0, rows).mlp(x, layer).float()
        assert launches == [layer.gate_proj.data_ptr(), layer.up_proj.data_ptr()]
        expected = ref.mlp(x, layer, swiglu=binding.rows.swiglu).float()
        error = (actual - expected).norm(dim=1)
        assert (error <= torch.finfo(torch.bfloat16).eps * expected.norm(dim=1)).all()


@pytest.fixture
def spark_weights(requires_gb10) -> ref.Weights:
    torch.manual_seed(44)
    device = current_device()
    cfg = config("sliding_attention")
    norm = torch.ones(cfg.hidden_size, device=device, dtype=torch.bfloat16)
    layer = w4_layer(cfg, norm)
    # A shared encoding would be wrong with distinct gate and up scales.
    layer.gate_proj.input_scale.fill_(0.017)
    layer.up_proj.input_scale.fill_(0.023)
    layer.down_proj.input_scale.fill_(0.05)
    embed = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device)
    return ref.Weights(cfg, embed, embed, (layer,), norm)


@pytest.mark.parametrize("rows", [273, prefill.CAPACITY])
def test_spark_chunk_mlp(spark_weights, rows):
    # The one-layer warm-up test only observes KV written before the MLP and tail logits.
    binding = prefill.bind(spark_weights, None)
    layer = spark_weights.layers[0]
    x = spark_weights.embed.new_empty((rows, spark_weights.config.hidden_size)).normal_()
    actual = binding.begin(0, len(x)).mlp(x, layer).float()
    expected = ref.mlp(x, layer).float()  # Independently quantizes gate and up.
    # Allow a BF16 rounding unit per row for different accumulation orders.
    error = (actual - expected).norm(dim=1)
    assert (error <= torch.finfo(torch.bfloat16).eps * expected.norm(dim=1)).all()


def test_spark_mlp_releases_workspace(spark_weights):
    binding = prefill.bind(spark_weights, None)
    assert binding.encoder is not None
    workspace = weakref.ref(binding.meta)
    del binding
    assert workspace() is None  # No cyclic GC required to release the stream's buffers.


@pytest.mark.parametrize("max_len", [512, 2064])
def test_spark_mlp_warms_every_tile(
    max_len,
    checkpoint,  # noqa: F811
    spark_weights,
    triton_compiles,
    record_compiles,
    monkeypatch,
):
    monkeypatch.setattr(chat, "CHUNK", 2048)
    device = spark_weights.embed.device
    options = driver.ChatOptions("megakernel", max_len=max_len)
    model = chat.load_chat_model(checkpoint, options, device=device)
    model.weights = spark_weights
    model.cache = ref.Cache.empty(spark_weights.config, model.max_len, device=device)
    binding = prefill.bind(spark_weights, None)
    model.target.prefill_binding = binding
    model.prefill_slot = binding.capture(model.cache, None)
    inventory = set(binding.kernels())
    native = set(binding.spark.kernels())
    portable = {(prefill_gemm.compile_activations, binding.encoder, binding.rows.arch)}
    launches = record_compiles(*(sys.modules[fn.__module__] for fn, *_ in inventory))
    modelopt._w4a16.device_caches.clear()
    model.warm_prefill()
    assert launches == inventory
    misses = {fn: fn.cache_info().misses for fn, *_ in inventory}
    triton_compiles.clear()
    reference = ref.Cache.empty(spark_weights.config, model.max_len, device=device)
    for rows in (17, 15, 16, 127, 128, 273, 1023, 1024, 2063):
        if rows >= max_len:
            break
        ids = [i % spark_weights.config.vocab_size for i in range(rows)]
        launches.clear()
        with torch.compiler.set_stance("fail_on_recompile"):
            actual = model.prefill(ids, 0)
        unused = portable if rows >= 128 else native
        assert launches == (inventory - unused if rows >= 16 else set())
        assert not triton_compiles, (rows, triton_compiles)
        assert all(fn.cache_info().misses == count for fn, count in misses.items())
        expected = prefill.prompt(
            model.weights, reference, ids, 0, chunk_size=chat.CHUNK, taps=(), commit=None
        )
        assert torch.isfinite(actual).all()
        # Only the last chunk contributes logits. The one-layer KV precedes its MLP.
        if (rows - 1) % chat.CHUNK + 1 >= 128:
            error = (actual.float() - expected.float()).norm()
            assert error <= torch.finfo(torch.bfloat16).eps * expected.float().norm()
        else:
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        for a, b in ((model.cache.k, reference.k), (model.cache.v, reference.v)):
            assert torch.isfinite(a[:, :rows]).all()
            assert torch.equal(a[:, :rows].view(torch.int16), b[:, :rows].view(torch.int16))
