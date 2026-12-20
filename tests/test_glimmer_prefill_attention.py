"""Glimmer's CUDA prefill attention, independent of the reference and decode kernels."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType

import pytest
import torch
from rich.console import Console
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import current_flash_attention_impl

from mega_decode.glimmer import chat, prefill, ref
from mega_decode.megakernel.chat import ChatOptions
from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.dynamic import dynamic_kv

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_layer import _graph_names
from .test_glimmer_ref import assert_bf16_accuracy


def test_fa4_unavailable(fake_gpu, monkeypatch, tmp_path, capsys):
    def route() -> prefill.Route:
        device = current_device()
        assert prefill.flash_attention(device) is None
        with FakeTensorMode():
            return prefill.Binding(device, [], prefill.hardware(device)).route

    # Do not let this simulated installation change a later test's backend.
    monkeypatch.setattr(prefill, "_load_fa4", prefill._load_fa4.__wrapped__)
    for capability in ((9, 0), (10, 1), (12, 1)):
        fake_gpu(capability)
        assert "FA4 not used: compute capability" in route().attention
    fake_gpu((10, 3))
    monkeypatch.setitem(sys.modules, "flash_attn.cute", ModuleType("flash_attn.cute [red]"))
    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    missing = route()
    assert missing.attention.startswith("PyTorch varlen; FA4 not used: ")
    assert "flash_attn.cute [red]" in missing.attention
    assert missing.fallback == "FA4 unavailable"

    monkeypatch.setattr(prefill, "console", Console(width=160, color_system=None))
    prefill._report.cache_clear()
    report = replace(missing, projections="BF16")
    report.report()
    report.report()
    prefill._report.cache_clear()
    assert capsys.readouterr().out.splitlines() == [
        f"Glimmer prefill attention: {missing.attention}",
        "Glimmer prefill rows: eager (unsupported target shape)",
        "Glimmer prefill projections: BF16",
        "Glimmer prefill: uncaptured (FA4 unavailable)",
    ]


@torch.no_grad()
def test_fa4_bound_outputs_follow_device_lengths(requires_blackwell, monkeypatch):
    device = current_device()
    varlen = prefill.flash_attention(device)
    assert varlen is not None
    from flash_attn.cute import flash_attn_varlen_func

    with monkeypatch.context() as patch:
        patch.setattr(prefill.importlib.metadata, "version", lambda name: "4.0.0b45")
        with pytest.raises(RuntimeError, match="flash-attn-4==4.0.0b44"):
            prefill._load_fa4.__wrapped__(prefill.hardware(device))

    capacity = prefill.CAPACITY
    binding = prefill.Binding(device, [], prefill.hardware(device))
    options = {"device": device, "dtype": torch.bfloat16}
    q = torch.randn(capacity, 32, 128, **options)
    k, v = torch.randn(2, 8192, 2, 128, **options)
    outputs = {left: torch.empty_like(q) for left in (-1, 2047)}

    def step():
        for left, out in outputs.items():
            result = prefill.fa4(
                q, k, v, left, varlen=varlen, cu_q=binding.cu_q, cu_k=binding.cu_k, out=out
            )
            assert result.data_ptr() == out.data_ptr()

    def record():
        # One 128-byte-per-CTA V descriptor array, not a fresh Q-sized output.
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        step()
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] - before == len(outputs)

    binding.begin(0, 1)
    graph, _ = capture_graph(device, step, record)
    for start, live in ((0, 1), (2048, 15), (4097, 169), (0, capacity), (4096, 1)):
        binding.begin(start, live)
        q[:live].normal_()
        q[live:].fill_(torch.nan)
        for plane in (k, v):
            plane[: start + live].normal_()
            plane[start + live :].fill_(torch.nan)
        for out in outputs.values():
            out.fill_(torch.nan)
        graph.replay()
        for left, out in outputs.items():
            expected, _ = flash_attn_varlen_func(
                q[:live],
                k,
                v,
                cu_seqlens_q=binding.cu_q,
                cu_seqlens_k=binding.cu_k,
                max_seqlen_q=capacity,
                max_seqlen_k=len(k),
                window_size=(left, 0),
                num_splits=1,
                disable_scheduler_metadata=True,
            )
            assert torch.equal(out[:live].view(torch.int16), expected.view(torch.int16))
            assert out[live:].isnan().all()


@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
@pytest.mark.parametrize("paged", [False, True])
@torch.no_grad()
def test_prompt_uses_warmed_fa4_on_a_batch_slot(
    checkpoint,  # noqa: F811
    monkeypatch,
    requires_blackwell,
    kv,
    paged,
):
    device = current_device()
    monkeypatch.setattr(chat, "CHUNK", 2048)
    # Exercise both cache formats and capacities independently of checkpoint policy.
    capacity = chat.MAX_LEN if paged else chat.DEFAULT_MAX_LEN
    package = ref.Checkpoint.read(checkpoint)
    package.config.max_position_embeddings = capacity
    monkeypatch.setattr(chat, "check_checkpoint", lambda *_: (package, kv))
    options = ChatOptions("megakernel", max_len=capacity, kv_cache=kv)
    with dynamic_kv(device) if paged else nullcontext() as pool:
        model = chat.load_chat_model(checkpoint, options, device=device)
        model.warm_prefill()
        from flash_attn.cute.interface import _flash_attn_fwd

        warmed = set(_flash_attn_fwd.compile_cache.cache)
        weights = model.weights
        slot = ref.Cache.empty(weights.config, capacity, sequences=2, device=device, kv=kv).slot(1)
        # A 4,097-row prompt, then a resumed suffix beyond the sliding window.
        length = 4097 + 2048 + 15
        oracle = ref.Cache.empty(weights.config, length, device=device, kv=kv)
        if kv == "nvfp4":
            slot.workspace().fill_(torch.nan)
        calls = 0
        fa4 = prefill.fa4

        def check(q, k, v, left, **kwargs):
            nonlocal calls
            calls += 1
            assert k.shape[0] == v.shape[0] == capacity
            return fa4(q, k, v, left, **kwargs)

        monkeypatch.setattr(prefill, "fa4", check)
        binding = prefill.bind(weights, None)
        start = 0
        for end in (4097, length):
            if paged:
                pool.ensure(slot.session_views(end))
            ids = [i % 200 for i in range(start, end)]
            actual = prefill.prompt(
                weights,
                slot,
                ids,
                start,
                chunk_size=chat.CHUNK,
                taps=(),
                commit=None,
                binding=binding,
            )
            for chunk in torch.tensor(ids, device=device).split(chat.CHUNK):
                expected, _ = ref.forward_tokens(
                    weights, oracle, chunk, start, last_only=True, kernels=ref.REFERENCE
                )
                start += len(chunk)
            # Empirical relative bounds for accumulated rounding over four
            # random layers. Quantized K/V can also cross an FP4 code boundary.
            budget = 0.25 if kv == "nvfp4" else 0.10
            for order in (2, torch.inf):
                delta = (actual - expected[0]).norm(p=order)
                assert delta <= budget * expected[0].norm(p=order)
            assert set(_flash_attn_fwd.compile_cache.cache) == warmed
        assert calls == 5 * len(weights.layers)


@pytest.mark.parametrize(
    "rows,end,splits",
    [
        (31, 2113, (1, 15, 16, 30)),
        # Row 16 moves the oldest visible key from 127 to 128, a new key tile.
        (31, 2190, (1, 15, 16, 17)),
        (2048, 3970, (1, 16, 17, 2047)),
    ],
)
@torch.no_grad()
def test_prefill_attention_replays_live_lengths_without_changing_sdpa(
    requires_blackwell, rows, end, splits
):
    device = current_device()
    previous = current_flash_attention_impl()
    varlen = prefill.flash_attention(device)
    assert varlen is not None
    from flash_attn.cute.interface import _flash_attn_fwd

    generator = torch.Generator(device=device).manual_seed(42)
    capacity = 4096
    options = {"generator": generator, "device": device, "dtype": torch.bfloat16}
    q = torch.randn(rows, 32, 128, **options)
    k, v = torch.randn(2, capacity, 2, 128, **options)
    for plane in (k, v):
        plane[end::2] = torch.nan
        plane[end + 1 :: 2] = torch.inf
    binding = prefill.Binding(device, [], prefill.hardware(device))

    def chunk(first: int, last: int, left: int) -> torch.Tensor:
        kernels = binding.begin(end - rows + first, last - first)
        assert kernels.attention is not None
        return kernels.attention(q[first:last], k, v, left)

    for left in (-1, 2047):
        full = chunk(0, rows, left)
        # Limit the FP64 score matrix, not the split and replay checks below.
        tail = q[-31:]
        eager = ref._eager_attention(tail, k[:end], v[:end], left)
        positions = torch.arange(end, device=device)
        age = positions[-len(tail) :, None] - positions
        visible = age >= 0
        if left >= 0:
            visible &= age <= left
        precise = torch.nn.functional.scaled_dot_product_attention(
            tail.double().transpose(0, 1),
            k[:end].double().transpose(0, 1),
            v[:end].double().transpose(0, 1),
            attn_mask=visible,
            enable_gqa=True,
        ).transpose(0, 1)
        assert_bf16_accuracy(full[-len(tail) :], eager, precise)

        # One graph must handle a resumed suffix as well as the original chunk.
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            assert binding.ops.attention is not None
            out = binding.ops.attention(q, k, v, left)
        graph.instantiate()
        assert any("FlashAttentionForwardSm100" in name for name in _graph_names(graph))
        warmed = set(_flash_attn_fwd.compile_cache.cache)
        for split in splits:
            prefix = chunk(0, split, left)
            suffix = chunk(split, rows, left)
            assert torch.equal(
                torch.cat((prefix, suffix)).view(torch.int16), full.view(torch.int16)
            )
            binding.begin(end - rows, split)
            graph.replay()
            assert torch.equal(out[:split].view(torch.int16), prefix.view(torch.int16))
        assert set(_flash_attn_fwd.compile_cache.cache) == warmed
    assert current_flash_attention_impl() == previous
