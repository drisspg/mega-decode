"""B200 T16 replay across two different ModelOpt recipes, without a checkpoint."""

import copy
from dataclasses import replace
from math import prod

import pytest
import torch
from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import layer_attention, modelopt, ref, runner
from mega_decode.glimmer.layer import _lookahead, compile_layer
from mega_decode.glimmer.target_sm100 import (
    ATTENTION_TASKS,
    DOWN_K,
    FULL_CTAS,
    PAIR_FLAGS,
    PAIR_MIN_KEYS,
    QKVG_CTAS,
    SPLIT_MIN_KEYS,
    GateWaves,
    I,
    K,
    M,
    TargetKernel,
    pairs,
    split_wide,
)
from mega_decode.glimmer.target_sm100_quant import CODES, SCALES, W4OnlyTarget, W4Target
from mega_decode.megakernel._prefetch_cubin import _TAB_PREFIX
from mega_decode.megakernel.constants import SMEM_BYTES, SMEM_HEADROOM
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.grid_sync import COHORT_SIZE, COUNTER_STRIDE
from mega_decode.megakernel.kv_cache import quantize_nvfp4_kv
from mega_decode.megakernel.spec import greedy_prefix

from .test_glimmer_layer import (
    NAN_SCALE,
    _graph_names,
    assert_as_close_as,
    assert_planes_equal,
    check_fp8_values,
    fill_history,
    nvfp4_rows,
)
from .test_glimmer_ref import assert_bf16_accuracy
from .test_glimmer_target_sm100 import TAPS, oracle, reject_full_grid
from .test_glimmer_tree import paths_for
from .test_megakernel_code_prefetch import _check_prefetch_images, _embedded_cubin


def w4_smem_budget(op: W4Target) -> int:
    sizes = {
        "A": op.w.n * op.w.producer.tx_bytes,
        "B": op.b.n * op.b.producer.tx_bytes,
        "DB": 4 * layer_attention.SPLIT_FLOATS,
        "Codes": op.raw.n * 2 * prod(CODES) * 2,
        "Scales": op.raw.n * 2 * prod(SCALES),
    }
    usage = SMEM_HEADROOM
    for buf in op.smem_plan.buffers.values():
        if buf.overlaps is None:
            usage += -usage % buf.align + sizes[buf.name]
    return usage


@pytest.mark.parametrize("ctas", [FULL_CTAS, QKVG_CTAS])
@pytest.mark.parametrize(
    "kernel,packing",
    [
        (W4Target, (2,) * 5 + (4,) * 3),
        (W4Target, (2,) * 5 + (5,) * 3),
        (W4OnlyTarget, (4,) * 8),
        (W4OnlyTarget, (4,) * 5 + (5,) * 3),
    ],
)
def test_w4_target_fits_sm100_shared_memory(kernel, packing, ctas):
    op = kernel.get_or_build(1e-6, 1e-6, 1.0, ctas, packing=packing, alias_check="strict")
    assert w4_smem_budget(op) <= SMEM_BYTES


def test_qkvg_lookahead_requires_matching_storage():
    def target(kernel, packing):
        return kernel.get_or_build(1e-6, 1e-6, 1.0, packing=packing, alias_check="strict")

    fp8 = target(W4Target, (2,) * 5 + (4,) * 3)
    direct = target(TargetKernel, (2,) * 8)
    bf16 = target(TargetKernel, (1,) * 4 + (2,) * 4)
    packed = target(TargetKernel, ())
    w4 = target(W4Target, (4,) + (1,) * 3 + (2,) * 4)
    assert fp8.lookahead == 4
    assert w4.lookahead == 0

    # Mixed BF16 and packed BF16 have equal factors but different layouts.
    ops = (fp8, direct, bf16, packed, packed, bf16, fp8, w4, fp8)
    matrices = [tuple(object() for _ in range(8)) for _ in ops]
    layers = [((m, ()) if op.mixed else m,) for m, op in zip(matrices, ops, strict=True)]
    for i, op in enumerate(ops):
        weights = _lookahead(i, op, layers, ops)
        if op is w4:
            assert weights is layers[i][0]
        elif i in (0, 3):
            assert weights == (layers[i][0], matrices[i + 1][:4], 1)
        else:
            assert weights == (layers[i][0], matrices[i][:4], 0)


@pytest.mark.parametrize(
    "start,window,expected",
    [
        (1023, 2048, False),
        (1024, 2048, True),
        (1025, 2048, True),
        (2049, 1023, False),
        (2049, 1024, True),
        (2049, 2065, True),  # Last T16 block; full attention uses max_len as its window.
    ],
)
def test_attention_pairs_by_prefix_and_window(start, window, expected):
    assert pairs(start, window) is expected


@pytest.mark.parametrize(
    "start,window,expected",
    [
        (SPLIT_MIN_KEYS - 1, 2 * SPLIT_MIN_KEYS, False),
        (SPLIT_MIN_KEYS, 2 * SPLIT_MIN_KEYS, True),
        (2 * SPLIT_MIN_KEYS, 2048, False),  # A sliding layer never splits.
    ],
)
def test_attention_splits_by_prefix_and_window(start, window, expected):
    assert split_wide(start, window) is expected


@pytest.mark.parametrize("ctas", [FULL_CTAS, QKVG_CTAS])
def test_gate_waves_publish_an_exact_down_prefix(ctas):
    waves = GateWaves(ctas)
    assert waves.early % COHORT_SIZE == 0
    early, late = [], []
    for t in range(ctas):
        assert waves.third(t) == waves.third(t ^ 1)  # multicast peers
        tiles = early if t < waves.early else late
        tiles.extend(waves.tile(t, n) for n in range(2 + waves.third(t)))
    for columns in (K, 2 * K, DOWN_K):
        split = waves.down_split(I // columns)
        assert 0 < split < I // columns
        assert len(early) * M == split * columns
    assert sorted(early) == list(range(len(early)))
    assert sorted(late) == list(range(len(early), I // M))


def fp8(proj: torch.nn.Linear, weight_scale: float, input_scale: float) -> modelopt.FP8:
    """Keep the activation quantizer in the promoted HF oracle, not just the weights."""
    ws = proj.weight.new_tensor(weight_scale, dtype=torch.float32)
    xs = proj.weight.new_tensor(input_scale, dtype=torch.float32)
    codes = (proj.weight.float() / ws).clamp(-448, 448).to(torch.float8_e4m3fn)
    proj.weight.copy_(codes).mul_(ws)

    def round_input(module: torch.nn.Module, args: tuple[torch.Tensor]) -> torch.Tensor:
        a = (args[0].bfloat16().float() / xs).clamp(-448, 448).to(torch.float8_e4m3fn)
        return a.double() * xs

    proj.register_forward_pre_hook(round_input)
    return modelopt.FP8(codes, ws, xs)


def nvfp4(
    proj: torch.nn.Linear, weight_scale: float, input_scale: float | None = None
) -> modelopt.NVFP4:
    n, k = proj.weight.shape
    device = proj.weight.device
    codes = torch.randint(256, (n, k // 2), device=device, dtype=torch.uint8)
    blocks = torch.rand(n, k // 16, device=device).to(torch.float8_e4m3fn)
    scale = torch.tensor(weight_scale, device=device, dtype=torch.float32)
    # Decode one nibble at a time to bound temporary storage on the 19968 x 6656 MLP.
    levels = proj.weight.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    table = torch.cat((levels, -levels))
    proj.weight[:, ::2] = table[(codes & 15).long()]
    proj.weight[:, 1::2] = table[(codes >> 4).long()]
    proj.weight.view(n, -1, 16).mul_(blocks.float().unsqueeze(-1)).mul_(scale)
    xs = None
    if input_scale is not None:
        xs = proj.weight.new_tensor(input_scale, dtype=torch.float32)

        def round_input(module: torch.nn.Module, args: tuple[torch.Tensor]) -> torch.Tensor:
            q = modelopt.quantize_nvfp4_activations(args[0].bfloat16(), xs)
            return q.double() * xs

        proj.register_forward_pre_hook(round_input)
    return modelopt.NVFP4(codes, blocks, scale, xs)


def mixed_weights(hf: MuseGlimmerTextModel, recipe: str) -> ref.Weights:
    """Keep the actual checkpoint storage formats; expand only the independent HF oracle."""
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    for name, weight in state.items():
        if name.endswith("layernorm.weight"):
            weight.normal_(0, 0.2)
    # Make token i+1 the clear greedy winner for token i, away from rounding ties.
    state["lm_head.weight"] = hf.embed_tokens.weight.roll(1, dims=0)
    weights = ref.weights_from_state_dict(hf.config, state)
    hf.norm = torch.nn.Identity()
    first, second = hf.double().layers
    attn = first.self_attn

    def projection(linear: torch.nn.Linear, scale: float, activation: float):
        if recipe == "w4":
            return nvfp4(linear, 16 * scale)
        return fp8(linear, scale, activation)

    a = replace(
        weights.layers[0],
        q=projection(attn.q_proj, 0.00031, 0.004),
        k=projection(attn.k_proj, 0.00042, 0.004),
        v=projection(attn.v_proj, 0.00053, 0.004),
        gate=projection(attn.gate_proj, 0.00064, 0.004),
        o=projection(attn.o_proj, 0.00075, 0.003),
        gate_proj=nvfp4(first.mlp.gate_proj, 0.007),
        up_proj=nvfp4(first.mlp.up_proj, 0.011),
        down_proj=(
            fp8(first.mlp.down_proj, 0.00061, 0.009)
            if recipe == "fp8-down"
            else nvfp4(first.mlp.down_proj, 0.005)
        ),
    )
    # Exercise the opposite feed order too: W4 and plain BF16 share the
    # attention input, then direct FP8 gate/up feed W4 Down (no gate waves).
    b = replace(
        weights.layers[1],
        q=(nvfp4(second.self_attn.q_proj, 0.005) if recipe == "fp8-down" else weights.layers[1].q),
        o=fp8(second.self_attn.o_proj, 0.00037, 0.005),
        gate_proj=fp8(second.mlp.gate_proj, 0.00048, 0.006),
        up_proj=fp8(second.mlp.up_proj, 0.00059, 0.006),
        down_proj=(
            nvfp4(second.mlp.down_proj, 0.005)
            if recipe == "fp8-down"
            else fp8(second.mlp.down_proj, 0.00061, 0.009)
        ),
    )
    if recipe == "fp8-qkvg":
        # Matching input formats allow the first layer to prefetch the second's
        # weights even though their MLP recipes and TMA rings differ.
        attn = second.self_attn
        b = replace(
            b,
            q=fp8(attn.q_proj, 0.00031, 0.005),
            k=fp8(attn.k_proj, 0.00042, 0.005),
            v=fp8(attn.v_proj, 0.00053, 0.005),
            gate=fp8(attn.gate_proj, 0.00064, 0.005),
        )
    return replace(weights, layers=(a, b))


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@pytest.mark.parametrize(
    "oversized,recipe",
    [
        (False, "mixed"),
        (True, "mixed"),
        (False, "w4"),
        (False, "fp8-down"),
        (False, "fp8-qkvg"),
        (True, "fp8-qkvg"),
    ],
)
@torch.no_grad()
def test_mixed_t16_acceptance_and_replay(oversized, recipe, monkeypatch):
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["sliding_attention", "full_attention"],
        # Exercise paired sliding attention on the compact grid, and a window
        # shorter than a stripe alongside paired full attention on the full grid.
        sliding_window=PAIR_MIN_KEYS + 5 if oversized else 23,
        layer_rope_theta=[500000.0, 0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    weights = mixed_weights(hf, recipe)
    promoted = replace(weights, lm_head=weights.lm_head.double())
    capacity = SPLIT_MIN_KEYS + 17 if recipe == "mixed" else 48
    cache = ref.Cache.empty(config, capacity, device=weights.embed.device)
    target = runner.Target(weights, cache, 16, TAPS)
    assert target.layers.op.fixed_tokens == 16 and target.layers.ctas == 148
    # Only a cache holding a block at SPLIT_MIN_KEYS builds the split stack.
    assert target.layers.split_from == (SPLIT_MIN_KEYS if recipe == "mixed" else None)
    offsets = torch.arange(1, 17, device="cuda")
    ids = offsets.clone()
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    if oversized and recipe == "mixed":
        # Grid rejection can trigger a retry only on a target's first eager pass.
        full = runner.Target(weights, cache, 16, TAPS)
        full_logits, full_features = full(ids, pos)
        assert full.layers.ctas == FULL_CTAS
    with monkeypatch.context() as patch:
        if oversized:
            # The first recipe fits. A failure on the second must not rerun the first.
            reject_full_grid(target.layers, patch, rejected=target.layers.mixed_ops[1])
        warm = target(ids, pos)
    if oversized:
        assert target.layers.ctas == 136
        # The retry ran only the second layer on 136 CTAs. Now run both on 136.
        compact_logits, compact_features = target(ids, pos)
        torch.testing.assert_close(warm, (compact_logits, compact_features), rtol=0, atol=0)
        if recipe == "mixed":
            assert torch.equal(full_logits, compact_logits)
            assert torch.equal(full_features, compact_features)
    assert {op.ctas for _, op, _ in target.kernels()} == {target.layers.ctas}
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits, features = target(ids, pos)
    graph.instantiate()
    names = _graph_names(graph)
    kernels = [op.get_name() for _, op, _ in target.kernels()]
    hits = [i for i, name in enumerate(names) if any(kernel in name for kernel in kernels)]
    assert len(hits) == 2 and hits[1] == hits[0] + 1
    if torch.cuda.graph_annotations.is_available():
        usage = {n["kernel_name"]: n["shared_mem_bytes"] for n in graph.get_graph_data()["nodes"]}
        for i, op in zip(hits, target.layers.mixed_ops, strict=True):
            # A driver without kernel names falls back to profiler names in _graph_names.
            if isinstance(op, W4Target) and names[i] in usage:
                assert usage[names[i]] == w4_smem_budget(op) <= SMEM_BYTES

    # Accept everything, then reject a suffix across the window boundary and
    # overwrite it with a different anchor. Both oracles read the same accepted KV.
    for start, commit in ((0, 16), (16, 12), (28, 1), (29, 16)):
        ids.copy_(offsets + start)
        ids[commit:].add_(64)
        pos.fill_(start)
        cache.k[:, start:].fill_(torch.nan)
        cache.v[:, start:].fill_(torch.nan)
        eager = ref.Cache(cache.k.clone(), cache.v.clone())
        scores, taps = ref.forward_tokens(weights, eager, ids, start, taps=TAPS, eager=True)
        x = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
        high, keys, values = oracle(hf, x, cache, start)
        features.fill_(torch.nan)
        graph.replay()
        count, _ = greedy_prefix(ids[1:], logits.argmax(-1), offsets)
        assert count.item() == commit
        assert_bf16_accuracy(features, taps, high)
        assert_bf16_accuracy(logits, scores, ref.logits(promoted, high[:, 0]))
        rows = slice(start, start + 16)
        for actual, low, exact in ((cache.k, eager.k, keys), (cache.v, eager.v, values)):
            assert_bf16_accuracy(actual[:, rows], low[:, rows], exact)
            low[:, rows] = actual[:, rows]
            torch.testing.assert_close(actual, low, rtol=0, atol=0, equal_nan=True)

    if recipe == "mixed":
        # The split stack swaps only the full-attention layer's kernel.
        target.layers.split = True
        target(ids, pos)
        split_graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(split_graph):
            _, split_features = target(ids, pos)
        split_graph.instantiate()
        target.layers.split = False
        for captured, ops in (
            (names, target.layers.mixed_ops),
            (_graph_names(split_graph), target.layers.split_ops),
        ):
            launched = [name for name in captured if "glimmer_layer_target" in name]
            assert len(launched) == len(ops)
            for name, op in zip(launched, ops):
                assert op.get_name() in name and ("_full" in name) == op.full
        assert [op.full for op in target.layers.split_ops] == [False, True]
        # Activate helpers on a captured graph, then split full attention's keys
        # over many CTAs on the final cache slot's odd tail, then rewind. Poison
        # every KV row outside all query windows. Below and above SPLIT_MIN_KEYS,
        # both stacks agree with the oracle.
        ids.copy_(offsets)
        flags = target.layers.state[PAIR_FLAGS::COUNTER_STRIDE]
        assert flags.numel() == ATTENTION_TASKS
        for start in (1023, 1024, SPLIT_MIN_KEYS - 1, capacity - 16, 31):
            windows = (config.sliding_window, capacity)
            pos.fill_(start)
            for kv in (cache.k, cache.v):
                kv[:, :start].normal_()
                kv[:, start:].fill_(torch.nan)
            eager = ref.Cache(cache.k.clone(), cache.v.clone())
            _, taps = ref.forward_tokens(weights, eager, ids, start, taps=TAPS, eager=True)
            x = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
            high, _, _ = oracle(hf, x, cache, start)
            first = max(0, start + 1 - config.sliding_window)
            cache.k[0, :first] = cache.v[0, :first] = torch.nan
            for replayed, out, splits in (
                (graph, features, False),
                (split_graph, split_features, True),
            ):
                helped = any(
                    pairs(start, w) and not (splits and split_wide(start, w)) for w in windows
                )
                # Neither peer waits for -1. Only active helpers overwrite it with 0.
                flags.fill_(-1)
                replayed.replay()
                assert (flags == (0 if helped else -1)).all()
                flags.zero_()
                assert_bf16_accuracy(out, taps, high)
                saved = out.clone()
                for scratch in target.layers.scratch:
                    scratch.fill_(torch.nan)
                replayed.replay()
                assert torch.equal(out, saved)

    if recipe == "mixed" and not oversized:
        # Force both signs of SwiGLU past E4M3's finite range in the last layer.
        weights.layers[-1].down_proj.input_scale.fill_(2**-16)
        graph.replay()
        act = target.layers.scratch[7]
        codes = act.view(torch.float8_e4m3fn)[:, : act.shape[1]].float()
        assert codes.amin() == -448 and codes.amax() == 448
        check_fp8_values(config, weights.layers[0])


def w4a4_weights(hf: MuseGlimmerTextModel) -> ref.Weights:
    """Glimmer 1.5 target recipe: W4A16 attention (4) + W4A4 MLP (5) on every layer."""
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    for name, weight in state.items():
        if name.endswith("layernorm.weight"):
            weight.normal_(0, 0.2)
    state["lm_head.weight"] = hf.embed_tokens.weight.roll(1, dims=0)
    weights = ref.weights_from_state_dict(hf.config, state)
    hf.norm = torch.nn.Identity()
    promoted_layers = hf.double().layers
    quantized = []
    for block, ref_block in zip(weights.layers, promoted_layers, strict=True):
        attn = ref_block.self_attn
        mlp = ref_block.mlp
        quantized.append(
            replace(
                block,
                q=nvfp4(attn.q_proj, 0.005),
                k=nvfp4(attn.k_proj, 0.006),
                v=nvfp4(attn.v_proj, 0.007),
                gate=nvfp4(attn.gate_proj, 0.008),
                o=nvfp4(attn.o_proj, 0.009),
                gate_proj=nvfp4(mlp.gate_proj, 0.007, input_scale=0.004),
                up_proj=nvfp4(mlp.up_proj, 0.011, input_scale=0.004),
                down_proj=nvfp4(mlp.down_proj, 0.005, input_scale=0.009),
            )
        )
    return replace(weights, layers=tuple(quantized))


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@pytest.mark.parametrize("oversized", [False, True])
@torch.no_grad()
def test_w4a4_t16_target_parity(oversized, monkeypatch):
    """B200 W4OnlyTarget on (4,4,4,4,4,5,5,5) matches ReferenceTarget, both unsplit and split-KV."""
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=23,
        layer_rope_theta=[500000.0, 0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    weights = w4a4_weights(hf)
    promoted = replace(weights, lm_head=weights.lm_head.double())
    capacity = SPLIT_MIN_KEYS + 17
    cache = ref.Cache.empty(config, capacity, device="cuda")
    oracle_cache = ref.Cache.empty(config, capacity, device="cuda")
    target = runner.Target(weights, cache, 16, TAPS)
    ref_target = ref.ReferenceTarget(weights, oracle_cache, 16, TAPS)

    assert target.layers.split_from == SPLIT_MIN_KEYS
    assert all(
        isinstance(op, W4OnlyTarget) and op.factors == (4, 4, 4, 4, 4, 5, 5, 5)
        for op in target.layers.mixed_ops
    )
    assert [isinstance(op, W4OnlyTarget) and op.full for op in target.layers.split_ops] == [
        False,
        True,
    ]

    offsets = torch.arange(1, 17, device="cuda")
    ids = offsets.clone()
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    with monkeypatch.context() as patch:
        if oversized:
            reject_full_grid(target.layers, patch)
        target(ids, pos)
    assert target.layers.ctas == (QKVG_CTAS if oversized else FULL_CTAS)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits, features = target(ids, pos)
    graph.instantiate()
    assert sum("mixed_44444555" in name for name in _graph_names(graph)) == 2

    # Unsplit replay across acceptance, rejection, and sliding-window rewind.
    for start, commit in ((0, 16), (16, 12), (28, 1), (29, 16)):
        ids.copy_(offsets + start)
        ids[commit:].add_(64)
        pos.fill_(start)
        for kv in (cache, oracle_cache):
            kv.k[:, start:].fill_(torch.nan)
            kv.v[:, start:].fill_(torch.nan)
        scores, taps = ref_target(ids, pos)
        x = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
        high, keys, values = oracle(hf, x, cache, start)
        features.fill_(torch.nan)
        graph.replay()
        count, _ = greedy_prefix(ids[1:], logits.argmax(-1), offsets)
        assert count.item() == commit
        assert_bf16_accuracy(features, taps, high)
        assert_bf16_accuracy(logits, scores, ref.logits(promoted, high[:, 0]))
        rows = slice(start, start + 16)
        for actual, low, exact in (
            (cache.k, oracle_cache.k, keys),
            (cache.v, oracle_cache.v, values),
        ):
            assert_bf16_accuracy(actual[:, rows], low[:, rows], exact)
            low[:, rows] = actual[:, rows]
            torch.testing.assert_close(actual, low, rtol=0, atol=0, equal_nan=True)

    if not oversized:
        # Both branches cross the sliding boundary at different physical rows.
        # On SM100 the Q/K owners precompute rotations before attention.
        tree = runner.Target(weights, cache, 16, TAPS, tree=True)
        assert all(isinstance(op, W4OnlyTarget) for op in tree.layers.mixed_ops)
        start = config.sliding_window - 3
        pos.fill_(start)
        branches = [[0, *range(i, 16, 2)] for i in (1, 2)]
        paths = paths_for(*branches).to(ids.device)
        _, tree_taps = tree(ids, pos, _paths=paths)
        kv_rows = [plane[:, start : start + 16].clone() for plane in (cache.k, cache.v)]
        for branch in branches:
            order = branch + [0] * (16 - len(branch))
            _, linear_taps = target(ids[order], pos)
            assert torch.equal(tree_taps[branch], linear_taps[: len(branch)])
            for packed, plane in zip(kv_rows, (cache.k, cache.v), strict=True):
                assert torch.equal(packed[:, branch], plane[:, start : start + len(branch)])

    # Split-KV W4OnlyTarget (full=True) replay across SPLIT_MIN_KEYS.
    target.layers.split = True
    target(ids, pos)
    split_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(split_graph):
        split_logits, split_features = target(ids, pos)
    split_graph.instantiate()
    target.layers.split = False
    split_names = [n for n in _graph_names(split_graph) if "mixed_44444555" in n]
    assert len(split_names) == 2 and "_full" not in split_names[0] and "_full" in split_names[1]

    ids.copy_(offsets)
    for start in (SPLIT_MIN_KEYS - 1, capacity - 16):
        pos.fill_(start)
        for kv in (cache, oracle_cache):
            kv.k[:, :start].normal_()
            kv.v[:, :start].normal_()
            kv.k[:, start:].fill_(torch.nan)
            kv.v[:, start:].fill_(torch.nan)
        oracle_cache.k[:, :start].copy_(cache.k[:, :start])
        oracle_cache.v[:, :start].copy_(cache.v[:, :start])
        scores, taps = ref_target(ids, pos)
        x = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
        high, _, _ = oracle(hf, x, cache, start)
        first = max(0, start + 1 - config.sliding_window)
        cache.k[0, :first] = cache.v[0, :first] = torch.nan
        for replayed, out_logits, out_features in (
            (graph, logits, features),
            (split_graph, split_logits, split_features),
        ):
            replayed.replay()
            assert_bf16_accuracy(out_features, taps, high)
            assert_bf16_accuracy(out_logits, scores, ref.logits(promoted, high[:, 0]))

    if not oversized:
        # Only the full-attention layer changes: quantize the same BF16 attention
        # rows in place, after either the window path or the split-KV merge.
        first_layer, last = weights.layers
        o = replace(last.o, input_scale=torch.tensor(0.003, device=ids.device))
        quantized = replace(weights, layers=(first_layer, replace(last, o=o)))
        probe = runner.Target(quantized, cache, 16, TAPS)
        for split, control in ((False, graph), (True, split_graph)):
            control.replay()
            expected = modelopt.quantize_nvfp4_activations(target.layers.scratch[6], o.input_scale)
            probe.layers.split = split
            probe.layers.scratch[6].fill_(torch.nan)
            probe(ids, pos)
            torch.testing.assert_close(probe.layers.scratch[6], expected, rtol=0, atol=0)

        # Force saturation in SwiGLU -> down_proj W4A4 scratch (max magnitude 6 * 448 = 2688).
        weights.layers[-1].down_proj.input_scale.fill_(2**-16)
        graph.replay()
        act = target.layers.scratch[7]
        assert torch.isfinite(act).all()
        assert act.amin() == -2688.0 and act.amax() == 2688.0


@pytest.mark.usefixtures("seed_torch", "release_cuda_memory", "requires_b200")
@torch.no_grad()
def test_w4a4_t16_scratch_quantization_bit_exact():
    """Both W4OnlyTarget activation quantizers (normalize and SwiGLU store_tile) match
    modelopt.quantize_nvfp4_activations bit for bit across all 16 tokens and features."""
    config = MuseGlimmerTextConfig(
        num_hidden_layers=1,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=["sliding_attention"],
        sliding_window=23,
        layer_rope_theta=[500000.0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    state = hf.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = hf.embed_tokens.weight.clone()
    weights = ref.weights_from_state_dict(config, state)
    h, m, q, kv = 6656, 19968, 4096, 256

    def zero_w4(n: int, k: int, input_scale: float | None = None) -> modelopt.NVFP4:
        return modelopt.NVFP4(
            torch.zeros(n, k // 2, device="cuda", dtype=torch.uint8),
            torch.ones(n, k // 16, device="cuda", dtype=torch.float8_e4m3fn),
            torch.tensor(1.0, device="cuda"),
            None if input_scale is None else torch.tensor(input_scale, device="cuda"),
        )

    # Zero o_proj keeps pre_ffn_norm input bit-exact; 16-column support on gate/up keeps
    # SwiGLU bit-exact before the TMEM store_tile butterfly quantizer.
    g_codes = torch.zeros(m, h // 2, device="cuda", dtype=torch.uint8)
    u_codes = torch.zeros(m, h // 2, device="cuda", dtype=torch.uint8)
    g_codes[:, :8] = torch.randint(256, (m, 8), device="cuda", dtype=torch.uint8)
    u_codes[:, :8] = torch.randint(256, (m, 8), device="cuda", dtype=torch.uint8)
    ones = torch.ones(m, h // 16, device="cuda", dtype=torch.float8_e4m3fn)
    block = replace(
        weights.layers[0],
        q=zero_w4(q, h),
        k=zero_w4(kv, h),
        v=zero_w4(kv, h),
        gate=zero_w4(q, h),
        o=zero_w4(h, q),
        gate_proj=modelopt.NVFP4(
            g_codes, ones, torch.tensor(0.05, device="cuda"), torch.tensor(0.004, device="cuda")
        ),
        up_proj=modelopt.NVFP4(
            u_codes,
            ones.clone(),
            torch.tensor(0.05, device="cuda"),
            torch.tensor(0.004, device="cuda"),
        ),
        down_proj=zero_w4(h, m, input_scale=0.009),
    )
    weights = replace(weights, layers=(block,))
    cache = ref.Cache.empty(config, 48, device="cuda")
    target = runner.Target(weights, cache, 16, (0,))
    ids = torch.arange(1, 17, device="cuda")
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    target(ids, pos)

    x0 = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
    y_ffn = ref.centered_norm(x0, block.pre_ffn_norm, config.rms_norm_eps)
    expected_norm = modelopt.quantize_nvfp4_activations(y_ffn, block.gate_proj.input_scale)
    torch.testing.assert_close(target.layers.scratch[0], expected_norm, rtol=0, atol=0)

    swiglu_ref = torch.nn.functional.silu(block.gate_proj.linear(y_ffn)) * block.up_proj.linear(
        y_ffn
    )
    expected_act = modelopt.quantize_nvfp4_activations(swiglu_ref, block.down_proj.input_scale)
    torch.testing.assert_close(target.layers.scratch[7], expected_act, rtol=0, atol=0)


def poison_rows(cache: ref.Cache, rows: slice) -> None:
    """Make ``rows`` unreadable again, as ``fill_history`` leaves a block before its append."""
    for i in range(len(cache.where)):
        fmt, *stored = cache.layer(i)
        for store in stored:
            if fmt == BF16:
                store[rows] = torch.nan
            else:
                store.codes[rows].random_(0, 256)
                store.scales[rows].view(torch.uint8).fill_(NAN_SCALE)


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize(
    "recipe,full",
    [
        ("44444555", 1),  # Glimmer 1.5. Its W4 Q compiles no KVPair.
        ("22222444", 0),  # A direct Q: KVPair helpers from PAIR_MIN_KEYS.
    ],
)
@torch.no_grad()
def test_nvfp4_kv_t16_target(recipe, full, oversized, monkeypatch):
    """Fused recipes on an NVFP4 cache: only full attention (layer ``full``) runs an NVFP4
    kernel, on the window, split-KV and, with a direct Q, paired paths. Each graph stores exactly
    the BF16 target's own K/V rows quantized and decodes against the oracle."""
    types, thetas = ["sliding_attention"] * 2, [500000.0] * 2
    types[full], thetas[full] = "full_attention", 0
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=6656,
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        layer_types=types,
        sliding_window=23,
        layer_rope_theta=thetas,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        vocab_size=128,
        eos_token_id=1,
        bos_token_id=2,
    )
    with torch.device("cuda"):
        hf = MuseGlimmerTextModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    weights = w4a4_weights(hf) if recipe == "44444555" else mixed_weights(hf, "mixed")
    capacity = SPLIT_MIN_KEYS + 17
    caches = (
        ref.Cache.empty(config, capacity, device="cuda", kv=NVFP4),
        ref.Cache.empty(config, capacity, device="cuda"),
    )
    target, control = (runner.Target(weights, cache, 16, TAPS) for cache in caches)
    stack = target.layers
    assert stack.split_from == SPLIT_MIN_KEYS
    for ops in (stack.mixed_ops, stack.split_ops):
        assert "".join(map(str, ops[full].factors)) == recipe
        assert [op.kv == NVFP4 for op in ops] == [i == full for i in range(2)]
    assert stack.mixed_ops[1 - full] is control.layers.mixed_ops[1 - full]
    assert [op.full for op in stack.split_ops] == [i == full for i in range(2)]

    offsets = torch.arange(1, 17, device="cuda")
    ids = offsets.clone()
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    with monkeypatch.context() as patch:
        if oversized:
            reject_full_grid(stack, patch)
        target(ids, pos)
    assert stack.ctas == (QKVG_CTAS if oversized else FULL_CTAS)
    if oversized:
        reject_full_grid(control.layers, monkeypatch)
    control(ids, pos)
    assert {op.ctas for _, op, _ in target.kernels()} == {stack.ctas}

    def capture(runner_target, split):
        runner_target.layers.split = split
        runner_target(ids, pos)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            outputs = runner_target(ids, pos)
        graph.instantiate()
        runner_target.layers.split = False
        return graph, outputs

    graphs = [capture(target, False), capture(target, True)]
    control_graph, (control_logits, control_features) = capture(control, False)
    for (graph, _), ops in zip(graphs, (stack.mixed_ops, stack.split_ops), strict=True):
        names = [n for n in _graph_names(graph) if "glimmer_layer_target" in n]
        assert len(names) == 2
        for name, op in zip(names, ops, strict=True):
            assert op.get_name() in name and ("_kvnvfp4" in name) == (op.kv == NVFP4)

    # Window attention, KVPair helpers from PAIR_MIN_KEYS where the recipe compiles them, and
    # the split from SPLIT_MIN_KEYS on the graph that captured it.
    nvfp4, bf16 = caches
    flags = stack.state[PAIR_FLAGS::COUNTER_STRIDE]
    direct_q = recipe[0] != "4"
    starts = (0, 16, 29, PAIR_MIN_KEYS + 3, SPLIT_MIN_KEYS - 1, SPLIT_MIN_KEYS, capacity - 16)
    for start in starts:
        ids.copy_((offsets + start) % config.vocab_size)
        pos.fill_(start)
        rows = slice(start, start + 16)
        fill_history(caches, start)
        expected, taps = ref.forward_tokens(weights, copy.deepcopy(nvfp4), ids, start, taps=TAPS)
        control_expected, control_taps = ref.forward_tokens(
            weights, copy.deepcopy(bf16), ids, start, taps=TAPS
        )
        control_graph.replay()
        for (graph, (logits, features)), split in zip(graphs, (False, True), strict=True):
            # Each graph appends the block itself, not onto the rows the other graph left.
            poison_rows(nvfp4, rows)
            # Neither peer waits for -1. Only active helpers overwrite it with 0.
            flags.fill_(-1)
            graph.replay()
            helped = (
                direct_q and pairs(start, capacity) and not (split and split_wide(start, capacity))
            )
            assert (flags == (0 if helped else -1)).all()
            flags.zero_()
            # Up to its full-attention layer the target runs the BF16 target's kernels on the
            # same input, so that layer projects the same K/V.
            for i in range(full):
                assert torch.equal(nvfp4.layer(i)[1][rows], bf16.k[i, rows])
            stores = zip(nvfp4.layer(full)[1:], (bf16.k[full], bf16.v[full]), strict=True)
            for store, twin in stores:
                assert_planes_equal(nvfp4_rows(store, rows), quantize_nvfp4_kv(twin[rows]))
                assert (store.scales[start + 16 :].view(torch.uint8) == NAN_SCALE).all()
            # A K or V value the kernel rounds differently from the oracle can take another
            # code, so allow a few times the BF16 target's own distance from its oracle.
            assert_as_close_as(features, taps, control_features, control_taps, 3)
            assert_as_close_as(logits, expected, control_logits, control_expected, 3)


@pytest.mark.usefixtures("requires_b200")
@pytest.mark.parametrize("kv, full", [(NVFP4, False), (NVFP4, True), (BF16, True), (BF16, False)])
def test_w4_target_streams_only_its_second_binary(kv, full, gpu_hardware, tmp_path, monkeypatch):
    """The second W4 binary relocates a prefetch table to the extent of its own text."""
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    # Norm epsilons no other test compiles, so this build is not already in memory.
    recipe = (4,) * 5 + (5,) * 3
    op = W4OnlyTarget(3e-6, 3e-6, 1.0, packing=recipe, full=full, kv=kv, alias_check="strict")
    compile_layer(op, gpu_hardware.gpu_arch)
    (obj,) = tmp_path.rglob("*.o")
    cubin = _embedded_cubin(obj.read_bytes())
    if kv == BF16 and not full:
        symbols = cubin.get_section_by_name(".symtab").iter_symbols()
        assert not any(symbol.name.startswith(_TAB_PREFIX) for symbol in symbols)
    else:
        _check_prefetch_images(cubin)
