"""B200 T16 verification from a FlashAttention prefill, without a checkpoint."""

import copy
import subprocess
import sys

import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import Int32, cute
from transformers import DynamicCache, MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import layer, packing, ref, runner

from .test_glimmer_layer import _graph_names, capture_layer_graph
from .test_glimmer_ref import assert_bf16_accuracy

TAPS = (1, 0)


def test_cached_launch_error_without_in_process_compilation(requires_cuda):
    # Recreate the TVM-FFI error returned by a cached object. Compiling any
    # kernel first would register CuTe's error translator and mask a missing import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from mega_decode.glimmer import layer; "
                "from tvm_ffi.core import Error; "
                "error = Error('CUDADialectError', 'CUDA Error Code: 720', '').py_error(); "
                "assert error.error_code == 720"
            ),
        ],
        check=True,
        timeout=60,
    )


@cute.kernel
def noop():
    pass


@cute.jit
def oversized_grid(state: cute.Tensor, stream: cuda.CUstream):
    # Never run the real layer with more CTAs than its scratch can hold.
    noop().launch(grid=(65536, 1, 1), block=(32, 1, 1), cooperative=True, stream=stream)


def reject_full_grid(stack: layer.Layers, monkeypatch, *, rejected=None):
    """Exercise real CUDA grid rejection on the chosen full-grid recipe."""
    reject = compile_tvm_ffi(
        oversized_grid,
        make_fake_compact_tensor(Int32, (stack.state.numel(),)),
        name="glimmer_oversized_grid",
        gpu_arch=stack.gpu_arch,
    )
    compile_layer = layer.compile_layer

    def with_rejection(op, arch):
        if op.ctas == 148 and (rejected is None or op is rejected):
            return lambda *args: reject(stack.state)
        return compile_layer(op, arch)

    monkeypatch.setattr(layer, "compile_layer", with_rejection)


def oracle(
    model: MuseGlimmerTextModel, x: torch.Tensor, cache: ref.Cache, start: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Start both oracles from the same rounded embeddings and committed KV."""

    def prefix(t: torch.Tensor) -> torch.Tensor:
        return t[:start].transpose(0, 1)[None].to(model.dtype)

    past = DynamicCache(
        [(prefix(k), prefix(v)) for k, v in zip(cache.k, cache.v, strict=True)],
        config=model.config,
    )
    out = model(inputs_embeds=x[None].to(model.dtype), cache=past, output_hidden_states=True)
    taps = torch.stack([out.hidden_states[i + 1][0] for i in TAPS], dim=1)
    # HF retains only window - 1 rows on the sliding layer, including this block.
    keys = torch.stack([state.keys[0, :, -len(x) :] for state in past.layers])
    values = torch.stack([state.values[0, :, -len(x) :] for state in past.layers])
    return taps, keys.transpose(1, 2), values.transpose(1, 2)


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@pytest.mark.parametrize("oversized", [False, True])
@torch.no_grad()
def test_t16_prefill_and_replay_after_rejection(record_compiles, oversized, monkeypatch):
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=23,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        layer_rope_theta=[500000.0, 0],
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = hf.embed_tokens.weight
    for name, weight in state.items():
        if name.endswith("layernorm.weight"):
            weight.normal_(0, 0.2)
    # The final tap is the residual before the model's output norm.
    hf.norm = torch.nn.Identity()
    precise = copy.deepcopy(hf).double()
    cache = ref.Cache.empty(config, layer.SPLIT_MIN_KEYS + 32, device="cuda")
    ordinary = runner.Target(ref.weights_from_state_dict(config, state), cache, 16, TAPS)
    projection_names = [name for name in state if name.endswith("_proj.weight")]
    for name in projection_names:
        original = state[name]
        state[name] = packing.pack_projection(original)
        assert torch.equal(packing.unpack_projection(state[name]), original)
    weights = ref.weights_from_state_dict(config, state, packed=True)
    target = runner.Target(weights, cache, 16, TAPS)
    stack = target.layers
    assert stack.op.split_kv
    matrices = [w for projections, *_ in stack.layers for w in projections]
    assert all(w.is_contiguous() and w.shape[-2:] == (256, 64) for w in matrices)
    packed = {state[name].data_ptr() for name in projection_names}
    assert {w.data_ptr() for w in matrices} == packed
    listed = set(target.kernels())
    assert stack.split_from == layer.SPLIT_MIN_KEYS
    assert [op.full for op in stack.split_ops] == [False, True]
    assert len(listed) == 2 and listed != set(ordinary.kernels())

    ids = torch.arange(16, device="cuda")
    x = hf.embed_tokens(ids)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    assert stack.ctas == 148
    if oversized:
        with (
            torch.cuda.graph(torch.cuda.CUDAGraph()),
            pytest.raises(RuntimeError, match="eagerly before graph capture"),
        ):
            stack(x, pos)
    with monkeypatch.context() as patch:
        if oversized:
            reject_full_grid(stack, patch)
        first = stack(x.clone(), pos)
    if oversized:
        assert stack.ctas == 136
    assert torch.equal(first, stack(x.clone(), pos))
    listed = set(target.kernels())
    calls = record_compiles(layer)
    graph, features = capture_layer_graph(stack, x, pos)
    stack.split = True
    split_graph, split_features = capture_layer_graph(stack, x, pos)
    stack.split = False
    assert calls == listed
    launched = [n for n in _graph_names(split_graph) if "glimmer_layer_target" in n]
    assert ["_full" in n for n in launched] == [False, True]

    cache.k.fill_(torch.nan)
    cache.v.fill_(torch.nan)
    # Reject four tentative rows, then rewind across the sliding-window boundary.
    for start in (0, 16, 28, 19):
        ids.add_(16)
        x.copy_(hf.embed_tokens(ids))
        eager = oracle(hf, x, cache, start)
        high = oracle(precise, x, cache, start)
        end = start + len(ids)
        saved = cache.k.clone(), cache.v.clone()
        if start == 0:
            _, actual = ref.forward_tokens(weights, cache, ids, start, taps=TAPS)
        else:
            # Cross uint32 wrap and the signed boundary in checked replays,
            # not in the graph's warm-up. Every cohort adds eight per layer.
            if start == 16:
                stack.state.fill_(-8)
            elif start == 28:
                stack.state.fill_(2**31 - 8)
            pos.fill_(start)
            features.fill_(torch.nan)
            for scratch in stack.scratch:
                scratch.fill_(torch.nan)
            graph.replay()
            actual = features
            assert torch.equal(x, actual[:, 0])
        assert_bf16_accuracy(actual, eager[0], high[0])
        for now, before, low, exact in zip(
            (cache.k, cache.v), saved, eager[1:], high[1:], strict=True
        ):
            assert_bf16_accuracy(now[:, start:end], low, exact)
            before[:, start:end] = now[:, start:end]
            torch.testing.assert_close(now, before, rtol=0, atol=0, equal_nan=True)

    # Reuse the long graph on either side of the split and after a rewind. Only the
    # second layer sees the whole prefix; the sliding layer uses the original kernel.
    for start in (stack.split_from - 1, stack.split_from + 5, stack.split_from):
        for store in (cache.k, cache.v):
            store[:, :start].normal_()
            store[:, start:].fill_(torch.nan)
        x.copy_(hf.embed_tokens(ids))
        eager = oracle(hf, x, cache, start)
        high = oracle(precise, x, cache, start)
        pos.fill_(start)
        split_features.fill_(torch.nan)
        stack.scratch[-1].fill_(torch.nan)
        split_graph.replay()
        assert stack.scratch[-1].isnan().all() == (start < stack.split_from)
        assert_bf16_accuracy(split_features, eager[0], high[0])
        if start < stack.split_from:
            x.copy_(hf.embed_tokens(ids))
            graph.replay()
            assert torch.equal(features, split_features)
        for now, low, exact in zip((cache.k, cache.v), eager[1:], high[1:], strict=True):
            assert_bf16_accuracy(now[:, start : start + len(ids)], low, exact)
            assert now[:, start + len(ids) :].isnan().all()
