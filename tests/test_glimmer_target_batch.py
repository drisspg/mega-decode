"""A fixed B200 verify graph must follow each slot's mask, not the longest prefix."""

from dataclasses import replace

import pytest
import torch
from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import (
    commit_kv,
    head_sm100,
    layer,
    mlp,
    modelopt,
    packing,
    prefill_gemm,
    prefill_kv,
    prefill_rows,
    ref,
)
from mega_decode.glimmer.batch import DecodeBatch
from mega_decode.glimmer.target_sm100 import SPLIT_MIN_KEYS, TargetKernel
from mega_decode.megakernel import draft_selector
from mega_decode.megakernel.device import Hardware
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.kv_cache import planes
from mega_decode.megakernel.sampling import GREEDY, Sampling

from .test_glimmer_dflash import full_head_draft
from .test_glimmer_layer import _graph_names, _nvfp4_matrix, capture_layer_graph
from .test_glimmer_layer_attention import (
    SplitProbe,
    compile_split_probe,
    decoded,
    nvfp4_history,
    split_edges,
    split_partials,
)
from .test_glimmer_mixed_sm100 import mixed_weights, w4a4_weights
from .test_glimmer_ref import assert_bf16_accuracy
from .test_glimmer_target_sm100 import TAPS, oracle, reject_full_grid

on_b200 = pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)


WINDOW = 2048


def config(*types: str, vocab_size: int = 128, theta: float = 500000.0) -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        num_hidden_layers=len(types),
        layer_types=list(types),
        sliding_window=WINDOW,
        layer_rope_theta=[theta if t == "sliding_attention" else 0 for t in types],
        rope_parameters={"rope_type": "default", "rope_theta": theta},
        vocab_size=vocab_size,
        eos_token_id=1,
        bos_token_id=2,
    )


def bf16_weights(hf: MuseGlimmerTextModel) -> tuple[ref.Weights, ref.Weights]:
    """Row-major and packed BF16 weights of ``hf``, which becomes their FP64 oracle."""
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    for name, weight in state.items():
        if name.endswith("layernorm.weight"):
            weight.normal_(0, 0.2)
    state["lm_head.weight"] = hf.embed_tokens.weight.roll(1, dims=0)
    row_major = ref.weights_from_state_dict(hf.config, state)
    for name, weight in state.items():
        if name.endswith("_proj.weight"):
            state[name] = packing.pack_projection(weight)
    packed = ref.weights_from_state_dict(hf.config, state, packed=True)
    # The output tap, before the learned final RMSNorm.
    hf.norm = torch.nn.Identity()
    hf.double()
    return row_major, packed


@pytest.mark.parametrize(
    "arch,sms,slots,steps,fixed",
    [
        pytest.param((10, 0), 148, 4, 16, True, id="b200-four"),
        pytest.param((10, 3), 152, 1, 16, True, id="gb300-one"),
        pytest.param((10, 3), 152, 5, 16, False, id="too-many-slots"),
        pytest.param((10, 3), 152, 2, 8, False, id="short-block"),
        pytest.param((10, 0), 147, 4, 16, False, id="small-grid"),
        pytest.param((12, 1), 48, 4, 16, False, id="gb10"),
    ],
)
def test_meta_recipe_batch_dispatch(monkeypatch, arch, sms, slots, steps, fixed):
    c = config("sliding_attention", "full_attention")
    blocks = (empty_meta_layer(c),) * 2
    hw = Hardware(arch, sms, 232448 if arch[0] == 10 else 101376)
    monkeypatch.setattr(layer, "hardware", lambda device: hw)
    cache = ref.Cache.empty(c, SPLIT_MIN_KEYS + 16, device="cpu", sequences=slots, kv=NVFP4)
    stack = layer.Layers(c, blocks, cache, slots * steps)
    assert stack.split_from is None  # One graph handles every set of starts.
    ops = [op for _, op, _ in stack.kernels()]
    assert [op.kv for op in ops] == [BF16, NVFP4]
    if fixed:
        assert all(isinstance(op, TargetKernel) and op.fixed_tokens == slots * steps for op in ops)
        assert [op.full for op in ops] == [False, True]
    else:
        assert all(isinstance(op, layer.LayerKernel) for op in ops)


def empty_meta_layer(c: MuseGlimmerTextConfig) -> ref.Layer:
    norm = torch.empty(c.hidden_size, dtype=torch.bfloat16)
    projections = {
        key: modelopt.NVFP4(
            torch.empty(n, k // 2, dtype=torch.uint8),
            torch.empty(n, k // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
            torch.ones(()) if key.endswith("_proj") else None,
        )
        for key, n, k in ref._projections(c).values()
    }
    return ref.Layer(norm, norm, norm, norm, **projections)


def test_spark_split_dispatch(monkeypatch):
    """On GB10 a full-attention layer splits long prefixes whatever formats store its weights
    and K/V, even where they differ between layers."""
    c = config("sliding_attention", "full_attention")
    meta = empty_meta_layer(c)
    w4 = {
        key: replace(getattr(meta, key), input_scale=None)
        for key in ("gate_proj", "up_proj", "down_proj")
    }
    w4a16 = replace(meta, **w4)
    fp8 = replace(meta, **{f: empty_fp8(getattr(meta, f)) for f in ("q", "k", "v", "gate", "o")})
    bf16 = replace(
        meta,
        **{
            field: torch.empty(n, k, dtype=torch.bfloat16)
            for field, n, k in ref._projections(c).values()
        },
    )

    def stack(blocks, *, arch=(12, 1), sms=48, capacity=8208, kv=BF16, slots=None, tokens=16,
              tree=False):  # fmt: skip
        hw = Hardware(arch, sms, 101376)
        monkeypatch.setattr(layer, "hardware", lambda device: hw)
        cache = ref.Cache.empty(c, capacity, device="cpu", sequences=slots, kv=kv)
        return layer.Layers(c, blocks, cache, tokens, tree=tree)

    for blocks in ((bf16,) * 2, (meta,) * 2, (w4a16,) * 2, (fp8,) * 2, (meta, bf16), (bf16, meta)):
        for kv in (BF16, NVFP4):
            solo = stack(blocks, kv=kv)
            assert solo.split_from == 8192
            assert [op.split_ctas for op in solo.mixed_ops] == [0, 0]
            assert [op.split_ctas for op in solo.split_ops] == [0, solo.ctas]
            assert [op.splits for op in solo.split_ops[1:]] == [6]
            # Only the schedule may differ between a layer's two kernels.
            assert solo.split_ops[0] is solo.mixed_ops[0]
            short, split = solo.mixed_ops[1], solo.split_ops[1]
            assert (split.factors, split.kv) == (short.factors, short.kv) and split.kv == kv
            assert {op for _, op, _ in solo.kernels()} == {*solo.mixed_ops, *solo.split_ops}
        assert stack(blocks, tokens=1).op.split_kv
        assert not stack(blocks, tokens=1, kv=NVFP4).op.split_kv
        assert not stack(blocks, tokens=1, slots=1).op.split_kv
        assert not stack(blocks, tokens=2).op.split_kv
        tree = stack(blocks, tree=True)
        assert tree.split_from == 8192
        assert [(op.tree, op.split_ctas) for op in tree.split_ops] == [(True, 0), (True, 48)]
        for fallback in (
            stack(blocks, capacity=8207),
            stack(blocks, sms=47),
            stack(blocks, arch=(10, 3), sms=144),
            stack(blocks, tokens=15),
            stack(blocks, tokens=1),  # plain decode
            stack(blocks, tokens=1, arch=(10, 3), sms=152),
            stack(blocks, slots=1),
            stack(blocks, tree=True, kv=NVFP4),
        ):
            assert fallback.split_from is None and not fallback.split_ops


def empty_fp8(w: modelopt.NVFP4) -> modelopt.FP8:
    n, half = w.weight.shape
    weight = torch.empty(n, 2 * half, dtype=torch.float8_e4m3fn)
    return modelopt.FP8(weight, torch.ones(()), torch.ones(()))


def test_fixed_batch_rejects_unsupported_width_or_recipe():
    c = config("full_attention")
    with pytest.raises(ValueError, match="1..4 independent slots"):
        layer._mixed_target(c, (), batch=5)
    with pytest.raises(ValueError, match="packed BF16 or Meta NVFP4"):
        layer._mixed_target(c, (4,) * 8, batch=2)
    with pytest.raises(ValueError, match="BF16 KV"):
        layer._mixed_target(c, (), kv=NVFP4, batch=2)


@on_b200
@pytest.mark.parametrize("packed", [False, True], ids=["w4a4", "packed"])
@torch.no_grad()
def test_mixed_length_verify_replay(packed, record_compiles, monkeypatch):
    c = config("sliding_attention", "full_attention")
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            c, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    weights = bf16_weights(hf)[1] if packed else w4a4_weights(hf)
    precise = replace(weights, lm_head=weights.lm_head.double())
    cache = ref.Cache.empty(c, 4113, device="cuda", sequences=4)
    stack = layer.Layers(c, weights.layers, cache, 64, TAPS)
    assert isinstance(stack.op, TargetKernel) and stack.op.fixed_tokens == 64
    pos = torch.zeros(4, device="cuda", dtype=torch.int32)
    x = weights.embed.new_zeros(64, c.hidden_size)
    # Retry the second layer only: the first layer already advanced the counters.
    with monkeypatch.context() as patch:
        if packed:
            reject_full_grid(stack, patch, rejected=stack.mixed_ops[1])
        stack(x, pos)
    assert stack.ctas == (136 if packed else 148)
    inventory = set(stack.kernels())
    calls = record_compiles(layer)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        taps = stack(x, pos)
    graph.instantiate()
    assert calls == inventory
    names = _graph_names(graph)
    assert len(names) == 2 and all("_batch_n64" in name for name in names)
    assert "_full" not in names[0] and "_full" in names[1]

    cache.k.normal_()
    cache.v.normal_()
    # Change both slot contents and which tasks use split partials. Overwrite
    # part of the first block, then rewind across both mask boundaries.
    for starts in ((40, 2047, 4095, 4096), (48, 2049, 4097, 4097), (7, 2048, 4096, 2049)):
        ids = torch.randint(3, c.vocab_size, (4, 16), device=x.device)
        x.copy_(ref.rms_norm(weights.embed[ids.flatten()], c.rms_norm_eps))
        pos.copy_(pos.new_tensor(starts))
        expected = []
        for slot, start in enumerate(starts):
            history = cache.slot(slot)
            target = ref.ReferenceTarget(weights, history, 16, TAPS)
            high, keys, values = oracle(hf, x[16 * slot : 16 * (slot + 1)], history, start)
            scores, features = target(ids[slot], pos[slot : slot + 1])
            appends = [
                (plane[:, start : start + 16].clone(), exact)
                for plane, exact in ((history.k, keys), (history.v, values))
            ]
            expected.append((scores, features, high, appends))
            for plane in (history.k, history.v):
                plane[:, start:].fill_(torch.nan)
        for scratch in stack.scratch:
            scratch.fill_(torch.nan)
        taps.fill_(torch.nan)
        graph.replay()
        assert torch.equal(x.view(torch.int16), taps[:, 0].view(torch.int16))
        logits = ref.logits(weights, x)
        for slot, start in enumerate(starts):
            scores, features, high, appends = expected[slot]
            rows = slice(16 * slot, 16 * (slot + 1))
            assert_bf16_accuracy(taps[rows], features, high)
            assert_bf16_accuracy(logits[rows], scores, ref.logits(precise, high[:, 0]))
            for plane, (low, exact) in zip((cache.k, cache.v), appends, strict=True):
                assert torch.isnan(plane[:, slot, start + 16 :]).all()
                assert_bf16_accuracy(plane[:, slot, start : start + 16], low, exact)


def w4_layer(c: MuseGlimmerTextConfig, norm: torch.Tensor) -> ref.Layer:
    projections = {
        key: _nvfp4_matrix(
            n, k, device=norm.device, input_scale=0.009 if key.endswith("_proj") else None
        )
        for key, n, k in ref._projections(c).values()
    }
    return ref.Layer(norm, norm, norm, norm, **projections)


class SparkGrid(Hardware):
    """A GB10's grid and layer schedule, compiled for the GPU that runs the test."""

    gb10, tcgen05 = True, False


@pytest.fixture
def spark_grid(requires_sm100_or_sm121, monkeypatch):
    torch.manual_seed(0)
    hw = SparkGrid(requires_sm100_or_sm121.capability, 48, 101376)
    monkeypatch.setattr(layer, "hardware", lambda device: hw)


def spark_model(weight_format):
    c = config("sliding_attention", "full_attention")
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            c, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    weights = {
        "bf16": lambda: bf16_weights(hf)[0],
        "w4a4": lambda: w4a4_weights(hf),
        "fp8-w4": lambda: mixed_weights(hf, "mixed"),
    }[weight_format]()
    return c, hf, weights


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions", "release_cuda_memory")
@pytest.mark.parametrize("weight_format", ["bf16", "w4a4"])
@torch.no_grad()
def test_spark_single_token_attention(weight_format, spark_grid):
    c, hf, weights = spark_model(weight_format)
    cache = ref.Cache.empty(c, 8200, device="cuda")
    stack = layer.Layers(c, weights.layers, cache, 1, TAPS)
    assert stack.op.split_kv
    for start in (0, 8197):
        ids = torch.randint(3, c.vocab_size, (1,), device="cuda")
        x = ref.rms_norm(weights.embed[ids], c.rms_norm_eps)
        pos = torch.tensor([start], device="cuda")
        planes = cache.k, cache.v
        for plane in planes:
            plane.normal_()
        high, *exact = oracle(hf, x, cache, start)
        _, low = ref.ReferenceTarget(weights, cache, 1, TAPS)(ids, pos)
        row = slice(start, start + 1)
        eager = [plane[:, row].clone() for plane in planes]
        for plane in planes:
            plane[:, start:].fill_(torch.nan)
        assert_bf16_accuracy(stack(x, pos), low, high)
        for plane, expected, precise in zip(planes, eager, exact, strict=True):
            assert_bf16_accuracy(plane[:, row], expected, precise)
            assert plane[:, start + 1 :].isnan().all()


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions", "release_cuda_memory")
@pytest.mark.parametrize("weight_format", ["bf16", "w4a4", "fp8-w4"])
@torch.no_grad()
def test_spark_split_attention_replay(weight_format, spark_grid):
    """The unsplit and split graphs both match HF at any start, and append the same K/V."""
    c, hf, weights = spark_model(weight_format)
    cache = ref.Cache.empty(c, 8224, device="cuda")
    stack = layer.Layers(c, weights.layers, cache, 16, TAPS)
    assert stack.split_from == 8192 and stack.split_ops[1].split_ctas == stack.ctas == 48
    pos = torch.tensor([8192], device="cuda")
    x = weights.embed.new_zeros(16, c.hidden_size)

    def capture(split: bool):
        stack.split = split
        stack(x, pos)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            taps = stack(x, pos)
        graph.instantiate()
        assert ["_split" in name for name in _graph_names(graph)] == [False, split]
        return graph, taps

    graphs = capture(False), capture(True)
    probe = SplitProbe.get_or_build(6, phases=(1, 2))
    run = compile_split_probe(probe, stack.gpu_arch)
    partials = split_partials((probe.units, 6, probe.tokens // probe.parts, probe.nq // probe.nkv))
    _, _, keys, values, window, _, _ = stack.layers[1]
    _, _, q, k, v, gate, out, *_ = stack.scratch
    expected = torch.empty_like(out)
    for start in (8192, 8208, 8197, 8179, 37, 0):
        ids = torch.randint(3, c.vocab_size, (16,), device="cuda")
        embedded = ref.rms_norm(weights.embed[ids], c.rms_norm_eps)
        pos.fill_(start)
        for plane in (cache.k, cache.v):
            plane.normal_()
        # A key that a range drops or counts twice moves the output past its rounding budget.
        edges = [i for i in split_edges(start, window, probe.parts, 6) if 0 <= i < start]
        values[edges] *= 100
        high, *exact = oracle(hf, embedded, cache, start)
        _, low = ref.ReferenceTarget(weights, cache, 16, TAPS)(ids, pos)
        block = slice(start, start + 16)
        eager = [plane[:, block].clone() for plane in (cache.k, cache.v)]
        appended = []
        for graph, taps in graphs:
            for buf in (cache.k[:, start:], cache.v[:, start:], *stack.scratch, taps):
                buf.fill_(torch.nan)
            x.copy_(embedded)
            graph.replay()
            assert_bf16_accuracy(taps, low, high)
            for plane, rows, precise in zip((cache.k, cache.v), eager, exact, strict=True):
                assert_bf16_accuracy(plane[:, block], rows, precise)
                assert plane[:, start + 16 :].isnan().all()
            appended.append([plane[:, block].clone() for plane in (cache.k, cache.v)])
        for unsplit, split in zip(*appended, strict=True):
            assert torch.equal(unsplit, split)

        # The split graph ran last. Its merge equals the B200 split's over the same six ranges.
        if not isinstance(weights.layers[1].o, modelopt.FP8):  # That quantizes ``out`` in place.
            run((q, k, v, keys, values, pos, stack.freq, gate, expected, partials), 0, window)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # The last row's K and V share a tile with rows that must not see them.
        visible = taps.clone()
        x.copy_(embedded)
        x[-1].fill_(torch.nan)
        graph.replay()
        assert keys[start + 15].isnan().all() and values[start + 15].isnan().all()
        assert torch.equal(taps[:-1], visible[:-1])


@torch.no_grad()
def test_spark_split_nvfp4_kv_replay(spark_grid):
    """An NVFP4 cache only changes how the split stages its tiles: the output equals the BF16
    split's over the decoded rows, bit for bit."""
    c = config("full_attention")
    norm = torch.ones(c.hidden_size, device="cuda", dtype=torch.bfloat16)
    cache = ref.Cache.empty(c, 8224, device="cuda", kv=NVFP4)
    stack = layer.Layers(c, (w4_layer(c, norm),), cache, 16)
    assert stack.split_from == 8192 and stack.split_ops[0].kv == NVFP4
    stack.split = True
    _, _, keys, values, window, _, _ = stack.layers[0]
    pos = torch.tensor([8192], device="cuda")
    x = norm.new_empty(16, c.hidden_size)
    stack(x.normal_(), pos)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stack(x, pos)
    probe = SplitProbe.get_or_build(6, phases=(1, 2))
    run = compile_split_probe(probe, stack.gpu_arch)
    partials = split_partials((probe.units, 6, probe.tokens // probe.parts, probe.nq // probe.nkv))
    _, _, q, k, v, gate, out, *_ = stack.scratch
    expected = torch.empty_like(out)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    for start in (8192, 8208, 8197, 8179, 37, 0):
        pos.fill_(start)
        for planes_ in (keys, values):
            history = nvfp4_history(rand, (cache.max_len,), 256, [start], 16)
            for plane, new in zip(planes_, history, strict=True):
                plane.copy_(new)
        x.normal_()
        saved = x.clone()
        graph.replay()
        assert x.isfinite().all()
        args = (q, k, v, decoded(keys), decoded(values), pos, stack.freq, gate, expected, partials)
        run(args, 0, window)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        x.copy_(saved)
        x[-1].fill_(torch.nan)
        graph.replay()
        assert torch.equal(out[:-1], expected[:-1])


@pytest.fixture
def nvfp4_batch(tmp_path) -> DecodeBatch:
    draft = full_head_draft(tmp_path, 64, 16, quantized_head=True)
    # Unlike the draft-only test, both target and drafter can now feed any token.
    table = draft.embed = draft.lm_head
    c = MuseGlimmerTextConfig(num_hidden_layers=1)
    norm = torch.ones(c.hidden_size, dtype=torch.bfloat16, device=table.device)
    weights = ref.Weights(c, table, table, (w4_layer(c, norm),), norm)
    batch = DecodeBatch(weights, 3, 64, draft=draft)
    assert batch.vocab is not None
    return batch


@on_b200
@torch.no_grad()
def test_batch_inventory_covers_greedy_and_sampled_steps(nvfp4_batch, record_compiles):
    batch = nvfp4_batch
    inventory = set(batch.kernels())
    prefill = set(batch.prefill_binding.kernels())
    calls = record_compiles(
        layer, head_sm100, draft_selector, mlp, commit_kv, prefill_gemm, prefill_rows, prefill_kv
    )
    # Recording reaches the complete inventory. A request only replays it.
    slot = batch.prefill_slots[0]
    assert slot.graph is not None
    batch.prefill_binding.capture(slot.cache, slot.draft_cache)
    assert calls == prefill
    assert prefill <= inventory
    calls.clear()
    batch.prefill(0, list(range(17)))
    assert not calls

    logits, _, _ = batch._verify(GREEDY)
    committed = batch.step(GREEDY)
    assert torch.equal(committed[:, 1:], logits.argmax(-1))
    assert any(isinstance(op, head_sm100.WinnerKernel) for _, op, *_ in calls)
    batch.step(Sampling(0.7))
    assert calls == inventory - prefill


@on_b200
@torch.no_grad()
def test_fused_greedy_step_matches_logits_per_slot(nvfp4_batch, monkeypatch):
    batch = nvfp4_batch
    anchors = batch.tokens.new_tensor([13, 37, 153])
    starts = batch.positions.new_tensor([2, 19, 41])
    cuts = anchors.new_tensor([0, 2, 15])
    drafts = anchors.new_zeros((3, 15))
    monkeypatch.setattr(batch.drafter, "propose", lambda *_: (drafts, None))
    batch.capture(GREEDY)
    for i in range(3):
        for plane in batch.session_tensors(i, 64):
            plane.normal_()
    # Both paths overwrite tentative cache rows before reading them. The
    # committed prefixes are disjoint from those writes and stay unchanged.
    batch.tokens.copy_(anchors)
    batch.positions.copy_(starts)
    # Plant each causal winner in turn, forcing a mismatch at a different row per slot.
    # Random proposals would let all three reject immediately even if swapped.
    for j in range(drafts.shape[1]):
        logits, _, _ = batch._verify(GREEDY)
        winner = logits[:, j].argmax(-1)
        drafts[:, j] = (winner + (cuts == j)) % logits.shape[-1]
    expected, accepted = batch.accept(*batch._verify(GREEDY), GREEDY)
    assert torch.equal(accepted, cuts)
    tokens, positions = batch.tokens.clone(), batch.positions.clone()
    assert len(set(tokens.tolist())) == len(anchors)
    batch.tokens.copy_(anchors)
    batch.positions.copy_(starts)
    batch.advance()
    assert torch.equal(batch.output, expected)
    assert torch.equal(batch.tokens, tokens)
    assert torch.equal(batch.positions, positions)
    assert batch.readout() == [row[1 : 1 + row[0]] for row in expected.tolist()]


@on_b200
@pytest.mark.parametrize(
    "slots,kv,packed,sliding,compact",
    [
        (1, BF16, False, False, False),
        (2, NVFP4, False, False, False),
        (3, BF16, False, False, False),
        (4, NVFP4, False, False, False),
        (4, BF16, False, False, False),
        (4, NVFP4, False, False, True),
        (4, BF16, False, False, True),
        (4, NVFP4, False, True, True),
        (4, BF16, True, True, False),
        *((slots, BF16, True, False, False) for slots in range(1, 5)),
    ],
)
@torch.no_grad()
def test_batch_matches_solo_bytes(slots, kv, packed, sliding, compact, monkeypatch):
    """Poison the shared workspace and every pending append before replay, including scales."""
    c = config("sliding_attention" if sliding else "full_attention")
    norm = torch.randn(c.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
    if packed:
        projections = {
            key: packing.pack_projection(norm.new_empty(n, k).normal_(std=0.012))
            for key, n, k in ref._projections(c).values()
        }
        blocks = (ref.Layer(norm, norm, norm, norm, **projections),)
    else:
        blocks = (w4_layer(c, norm),)
    cache = ref.Cache.empty(c, 120016, device=norm.device, sequences=slots, kv=kv)
    stack = layer.Layers(c, blocks, cache, 16 * slots, (0,))
    assert isinstance(stack.op, TargetKernel) and stack.op.full == (not sliding)
    assert stack.op.kv == (BF16 if sliding else kv)
    pos = torch.zeros(slots, device=norm.device, dtype=torch.int32)
    x = norm.new_empty(16 * slots, c.hidden_size).normal_()
    with monkeypatch.context() as patch:
        if compact:
            reject_full_grid(stack, patch)
        graph, taps = capture_layer_graph(stack, x, pos)
    assert stack.ctas == (136 if compact else 148)
    _, keys, values = cache.layer(0)
    data = (*planes(keys), *planes(values))
    for t in data:
        if t.dtype == torch.bfloat16:
            t.normal_()
        elif t.dtype == torch.uint8:
            t.random_(0, 256)
        else:
            t.view(torch.uint8).random_(32, 56)
    # One slot uses the last legal block and an idle slot rewrites position zero.
    starts = (cache.max_len - 16, 0, 32768, SPLIT_MIN_KEYS - 1)[:slots]
    pos.copy_(pos.new_tensor(starts))
    x.normal_()
    # Reuse the same histories, but never let a solo append prime the batch.
    expected = x.clone()
    saved = []
    for i, start in enumerate(starts):
        solo = layer.Layers(c, blocks, cache.slot(i), 16)
        solo.split = solo.split_from is not None and start >= solo.split_from
        solo(expected[16 * i : 16 * (i + 1)], pos[i : i + 1].long())
        saved.append([t[i, start : start + 16].clone() for t in data])
    original = x.clone()
    for boundary in (-8, 2**31 - 8):
        stack.state.fill_(boundary)
        x.copy_(original)
        for t in data:
            for i, start in enumerate(starts):
                t[i, start:].view(torch.uint8).fill_(255)
        for scratch in stack.scratch:
            scratch.fill_(torch.nan)
        graph.replay()
        assert torch.equal(x.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(taps[:, 0].view(torch.int16), expected.view(torch.int16))
        for i, start in enumerate(starts):
            for t, before in zip(data, saved[i], strict=True):
                after = t[i, start : start + 16].view(torch.uint8)
                assert torch.equal(after, before.view(torch.uint8))
                assert (t[i, start + 16 :].view(torch.uint8) == 255).all()
