"""Glimmer warm-up: no Triton or FA4 compilation for a new prompt length afterwards, and no write
through a dynamic page it has not reserved."""

import sys
from dataclasses import replace
from functools import cache
from threading import get_ident

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.glimmer import chat, dflash, modelopt, prefill, prefill_gemm, ref, serve
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dynamic import dynamic_kv
from mega_decode.megakernel.paging import checked

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_dflash import save_dflash2_checkpoint
from .test_glimmer_layer import _nvfp4_matrix
from .test_glimmer_target_batch import config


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
    binding = prefill.bind(model.weights, model.drafter.weights)
    model.target.prefill_binding = binding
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
        if binding is not None:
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
        fed, feed = [], prefill.prompt

        def writable(t: torch.Tensor, position: int) -> bool:
            access = checked(cu.cuMemGetAccess(pool.prop.location, t[position].data_ptr()))
            return access == cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        def check_writable(weights, cache, ids, start, **kwargs):
            end = start + len(ids)
            for view in views:
                for layer in view:
                    step = max(1, pool.size // layer[0].nbytes)
                    positions = {*range(start, end, step), end - 1}
                    assert all(writable(layer, p) for p in positions), (tuple(layer.shape), start)
            fed.append(end)
            return feed(weights, cache, ids, start, **kwargs)

        monkeypatch.setattr(prefill, "prompt", check_writable)
        model.warm_prefill()
    assert max(fed) == chat.CHUNK + 16


def test_spark_mlp_warms_every_tile(
    checkpoint,  # noqa: F811
    requires_gb10,
    triton_compiles,
    record_compiles,
    monkeypatch,
):
    monkeypatch.setattr(chat, "CHUNK", 2048)
    device = current_device()
    options = driver.ChatOptions("megakernel", max_len=2064)
    model = chat.load_chat_model(checkpoint, options, device=device)
    cfg = config("sliding_attention")
    scales = {"gate_proj": 0.017, "up_proj": 0.023, "down_proj": 0.05}
    matrices = {
        field: _nvfp4_matrix(n, k, device=device, input_scale=scales.get(field))
        for field, n, k in ref._projections(cfg).values()
    }
    norm = torch.ones(cfg.hidden_size, device=device, dtype=torch.bfloat16)
    layer = ref.Layer(norm, norm, norm, norm, **matrices)
    embed = torch.randn((128, cfg.hidden_size), dtype=torch.bfloat16, device=device)
    model.weights = ref.Weights(cfg, embed, embed, (layer,), norm)
    model.cache = ref.Cache.empty(cfg, model.max_len, device=device)
    binding = prefill.bind(model.weights, None)
    assert binding.encoder is not None
    model.target.prefill_binding = binding
    encoder = (prefill_gemm.compile_activations, binding.encoder, binding.rows.arch)
    launches = record_compiles(prefill_gemm)
    modelopt._w4a16.device_caches.clear()
    model.warm_prefill()
    triton_compiles.clear()
    reference = ref.Cache.empty(cfg, model.max_len, device=device)
    for rows in (17, 15, 16, 1023, 1024, 2063):
        ids = [i % 128 for i in range(rows)]
        launches.clear()
        actual = model.prefill(ids, 0)
        assert (encoder in launches) == (rows >= 16)
        assert not triton_compiles, (rows, triton_compiles)
        expected = prefill.prompt(
            model.weights, reference, ids, 0, chunk_size=chat.CHUNK, taps=(), commit=None
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for a, b in ((model.cache.k, reference.k), (model.cache.v, reference.v)):
            torch.testing.assert_close(a[:, :rows], b[:, :rows], rtol=0, atol=0)
