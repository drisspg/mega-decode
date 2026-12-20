"""Check layer fusion on the production CUDA graph, not just its compile inventory."""

import copy
from dataclasses import replace
from graphlib import TopologicalSorter

import pytest
import torch
from transformers import MuseGlimmerForConditionalGeneration, MuseGlimmerTextModel

from mega_decode.glimmer import chat, commit_kv, layer, layer_quant, mlp, modelopt, ref, runner
from mega_decode.glimmer.dflash import (
    DFlash2Config,
    ReferenceDFlash,
    dflash2_weights_from_state_dict,
    grouped_conv,
)
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.device import current_device, hardware
from mega_decode.megakernel.dynamic import dynamic_kv
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv, quantize_nvfp4_kv
from mega_decode.megakernel.paging import paged_kv

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_dflash import make_dflash2_state
from .test_glimmer_modelopt import save_mixed
from .test_glimmer_ref import assert_bf16_accuracy


@pytest.fixture
def mixed_weights(checkpoint):  # noqa: F811
    config = ref.MuseGlimmerTextConfig.from_pretrained(checkpoint)
    config.intermediate_size = 1536  # W4 Down spans a full and a partial 1024-column stage.
    target = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16)
    state = target.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = target.embed_tokens.weight.clone()
    mixed = checkpoint / "mixed"
    mixed.mkdir()
    save_mixed(mixed, config, state)
    return ref.load_weights(mixed, device="cuda")


def capture_layer_graph(stack: layer.Layers, x: torch.Tensor, pos: torch.Tensor):
    """Inspect the actual graph nodes, independent of process-wide CUPTI sessions."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        stack(x, pos)
        with torch.cuda.graph(graph, stream=stream):
            features = stack(x, pos)
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()
    if not torch.cuda.graph_annotations.is_available():
        # Older drivers lack grid metadata. Count the actual launches via CUPTI.
        names = _graph_names(graph)
        assert len(names) == len(stack.layers)
        assert all(stack.op.get_name() in name for name in names)
        return graph, features
    nodes = graph.get_graph_data()["nodes"]
    assert len(nodes) == len(stack.layers)
    for node in nodes:
        assert node["node_type"] == "kernel"
        if node["kernel_name"] is not None:  # Driver lookup is best effort.
            assert stack.op.get_name() in node["kernel_name"]
        assert node["grid_dim"] == (stack.ctas, 1, 1)
    return graph, features


def _graph_names(graph: torch.cuda.CUDAGraph) -> list[str]:
    # Single-stream capture. Follow the dependencies, not driver enumeration
    # order. A second CUPTI session in the same process can return no events.
    if torch.cuda.graph_annotations.is_available():
        nodes = graph.get_graph_data()["nodes"]
        if all(node["node_type"] != "kernel" or node["kernel_name"] for node in nodes):
            order = TopologicalSorter({n["index"]: n["dependencies"] for n in nodes})
            return [nodes[i]["kernel_name"] or nodes[i]["node_type"] for i in order.static_order()]

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as snapshot:
        graph.replay()
        torch.cuda.synchronize()
    return [e.name for e in snapshot.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def _nvfp4_matrix(
    rows: int,
    cols: int,
    *,
    device: str | torch.device = "cpu",
    weight_scale: float = 0.013,
    input_scale: float | None = None,
) -> modelopt.NVFP4:
    codes = torch.randint(256, (rows, cols // 2), device=device, dtype=torch.uint8)
    blocks = torch.rand(rows, cols // 16, device=device).to(torch.float8_e4m3fn)
    scale = torch.tensor(weight_scale, device=device, dtype=torch.float32)
    act = (
        None
        if input_scale is None
        else torch.tensor(input_scale, device=device, dtype=torch.float32)
    )
    return modelopt.NVFP4(codes, blocks, scale, act)


def test_bind_7_matrix_draft_and_w4a4_groups():
    """7-matrix draft layers align Q/K/V and gate/up properly; W4A4 enforces shared scales."""
    h, m, q, kv = 256, 512, 256, 128
    draft_shapes = ((q, h), (kv, h), (kv, h), (h, q), (m, h), (m, h), (h, m))
    device = torch.device("cpu")

    # 7-matrix draft layer: o_proj (3) differs from q/k/v (0..2), down_proj (6) differs from up_proj (5).
    def bf(shape):
        return torch.empty(shape, dtype=torch.bfloat16)

    draft_w4a16 = tuple(_nvfp4_matrix(*s) for s in draft_shapes)
    packing, _ = layer_quant.bind(draft_w4a16, draft_shapes, device)
    assert packing == (4, 4, 4, 4, 4, 4, 4)

    draft_mixed = (
        _nvfp4_matrix(q, h, input_scale=0.05),
        _nvfp4_matrix(kv, h, input_scale=0.05),
        _nvfp4_matrix(kv, h, input_scale=0.05),
        bf((h, q)),  # o_proj is not in q/k/v group
        _nvfp4_matrix(m, h, input_scale=0.04),
        _nvfp4_matrix(m, h, input_scale=0.04),
        bf((h, m)),  # down_proj is not in gate/up group
    )
    packing, (weights, scales) = layer_quant.bind(draft_mixed, draft_shapes, device)
    assert packing == (5, 5, 5, 1, 5, 5, 1)
    assert len(weights) == 7 and len(scales[0]) == 3 and len(scales[3]) == 0

    # Draft gate_proj (4) vs up_proj (5) format mismatch must fail.
    bad_gate_up_fmt = list(draft_mixed)
    bad_gate_up_fmt[5] = _nvfp4_matrix(m, h)  # W4A16 vs W4A4
    with pytest.raises(layer_quant.UnsupportedRecipe):
        layer_quant.bind(tuple(bad_gate_up_fmt), draft_shapes, device)

    # Draft gate_proj (4) vs up_proj (5) input_scale mismatch must fail.
    bad_gate_up_scale = list(draft_mixed)
    bad_gate_up_scale[5] = _nvfp4_matrix(m, h, input_scale=0.08)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        layer_quant.bind(tuple(bad_gate_up_scale), draft_shapes, device)

    # Draft q/k/v (0..2) input_scale mismatch must fail.
    bad_qkv_scale = list(draft_mixed)
    bad_qkv_scale[1] = _nvfp4_matrix(kv, h, input_scale=0.09)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        layer_quant.bind(tuple(bad_qkv_scale), draft_shapes, device)

    # 8-matrix target layer: (4,4,4,4,4,5,5,5) binds cleanly; W4A4 mismatches fail.
    target_shapes = ((q, h), (kv, h), (kv, h), (q, h), (h, q), (m, h), (m, h), (h, m))
    target_w4a4 = tuple(
        _nvfp4_matrix(*s, input_scale=0.04 if i in (5, 6) else (0.06 if i == 7 else None))
        for i, s in enumerate(target_shapes)
    )
    packing, (_, scales) = layer_quant.bind(target_w4a4, target_shapes, device)
    assert packing == (4, 4, 4, 4, 4, 5, 5, 5)
    assert all(len(scales[i]) == 2 for i in range(5))
    assert all(len(scales[i]) == 3 for i in range(5, 8))

    bad_target_scale = list(target_w4a4)
    bad_target_scale[6] = _nvfp4_matrix(m, h, input_scale=0.08)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        layer_quant.bind(tuple(bad_target_scale), target_shapes, device)

    bad_target_attn = list(target_w4a4)
    bad_target_attn[0] = _nvfp4_matrix(q, h, input_scale=0.05)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        layer_quant.bind(tuple(bad_target_attn), target_shapes, device)


def _before_down(config, layers, x, pos, sequences=None):
    """Run the same stack with W4A16 Down last, leaving its exact BF16 input in scratch."""
    *prefix, last = layers
    block = replace(last, down_proj=replace(last.down_proj, input_scale=None))
    steps = len(x) // (sequences or 1)
    cache = ref.Cache.empty(config, steps, device=x.device, sequences=sequences)
    stack = layer.Layers(config, (*prefix, block), cache, len(x))
    stack(x.clone(), pos)
    return stack.scratch[-2 if stack.op.draft else -1]


@pytest.fixture
def w4a4_weights(checkpoint):  # noqa: F811
    torch.manual_seed(17)
    config = ref.MuseGlimmerTextConfig.from_pretrained(checkpoint)
    config.num_hidden_layers = 2
    config.layer_types = ["sliding_attention", "full_attention"]
    config.layer_rope_theta = [500000.0, 0]
    config.intermediate_size = 1536  # W4 Down spans a full and a partial 1024-column stage.
    with torch.device("cuda"):
        model = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16).eval()
    state = model.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = model.embed_tokens.weight.clone()
    weights = ref.weights_from_state_dict(config, state)
    h, m = config.hidden_size, config.intermediate_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    w4a4_layers = []
    for block in weights.layers:
        w4a4_layers.append(
            replace(
                block,
                q=_nvfp4_matrix(q, h, device="cuda", weight_scale=0.004),
                k=_nvfp4_matrix(kv, h, device="cuda", weight_scale=0.004),
                v=_nvfp4_matrix(kv, h, device="cuda", weight_scale=0.004),
                gate=_nvfp4_matrix(q, h, device="cuda", weight_scale=0.004),
                o=_nvfp4_matrix(h, q, device="cuda", weight_scale=0.002),
                gate_proj=_nvfp4_matrix(
                    m, h, device="cuda", weight_scale=0.004, input_scale=0.005
                ),
                up_proj=_nvfp4_matrix(m, h, device="cuda", weight_scale=0.004, input_scale=0.005),
                down_proj=_nvfp4_matrix(
                    h, m, device="cuda", weight_scale=0.003, input_scale=0.008
                ),
            )
        )
    return replace(weights, layers=tuple(w4a4_layers))


@pytest.mark.parametrize("width", [9, 16])
@torch.no_grad()
def test_spark_scale_prefetch_replay(requires_gb10, w4a4_weights, width):
    """Moving W4 scale reads across the stage wait must not change any output bits."""
    config = w4a4_weights.config
    cache = ref.Cache.empty(config, 2 * width, device="cuda")
    stack = layer.Layers(config, w4a4_weights.layers, cache, width, taps=(0, 1))
    x = torch.randn(width, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    check_scale_prefetch_replay(stack, cache, x)


@torch.no_grad()
def test_spark_packed_draft_replay(requires_gb10, monkeypatch):
    """Five launches, each with a half-filled last W4 stage and three attention waves."""
    torch.manual_seed(0)
    config = DFlash2Config(vocab_size=256)
    state = make_dflash2_state(config, device="cuda", quantized=True)
    for key, t in state.items():
        if key.endswith(".weight_scale"):
            t.view(torch.uint8).random_(64, 127)  # 127 would be E4M3 NaN
        elif key.endswith(".weight_scale_2"):
            t.fill_(0.00004)
        elif key.endswith(".kernel_projection.weight"):
            # Both signs, all 32 exponent codes and all mantissa bits.
            bits = t.view(torch.int16)
            bits.random_(-32768, 32768).bitwise_and_(~0x7000).add_(95 << 7)
    weights = dflash2_weights_from_state_dict(config, state, quantized=True)
    cache = ref.Cache.empty(config, 64, device="cuda")
    # Prefill and concurrent decode still use the original checkpoint tensors.
    last = weights.layers[-1]
    scales = last.down_proj.weight_scale.view(torch.uint8)
    delta = last.mlp_conv.kernel_projection
    original = scales.clone(), delta.clone()
    stack = layer.DraftLayers(weights, cache)
    assert torch.equal(scales, original[0]) and torch.equal(delta, original[1])
    assert len(stack.layers) == 5 and stack.op.packed_draft and stack.ctas == 43

    def fallback(plane, bad):
        # One outlier in the last layer must disable packing across the stack.
        saved = plane[-1, -1].clone()
        plane[-1, -1] = bad
        plain = layer.DraftLayers(weights, cache)
        assert not any(op.packed_draft for op in plain.mixed_ops)
        plane[-1, -1] = saved

    fallback(scales, 63)
    fallback(scales, 128)
    fallback(delta, 0.0)
    fallback(delta, 1.0)

    def no_space(weight):
        raise torch.OutOfMemoryError

    # Fail after the first plane has been packed. The original stack must still run.
    monkeypatch.setattr(layer.draft_packing, "_delta", no_space)
    oracle = layer.DraftLayers(weights, cache)
    assert not oracle.op.packed_draft
    x = torch.randn(config.block_size, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    check_scale_prefetch_replay(stack, cache, x, oracle=oracle)


def check_scale_prefetch_replay(stack, cache, x, *, oracle=None):
    """Replay after a populated prefix, with the original scheduling as a bitwise oracle."""
    pos = torch.zeros(1, device=x.device, dtype=torch.long)
    if oracle is None:
        stack(x.clone(), pos)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            taps = stack(x, pos)
        oracle = stack
    else:
        original = x.clone()
        graph, taps = capture_layer_graph(stack, x, pos)
        x.copy_(original)  # The eager warmup wrote the prefix and updated x in place.

    # A deeper ring reads scales after the wait and visits queries in token order.
    oracle.mixed_ops = tuple(op.with_settings(stages=3) for op in oracle.mixed_ops)
    width = len(x)
    pos.fill_(width)
    residual = x.clone()
    expected = oracle(residual, pos)
    k, v = cache.k[:, width : 2 * width], cache.v[:, width : 2 * width]
    keys, values = k.clone(), v.clone()
    for buf in (k, v, *stack.scratch):
        buf.fill_(torch.nan)
    graph.replay()
    for got, want in ((x, residual), (taps, expected), (k, keys), (v, values)):
        assert torch.isfinite(got).all()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("width", [7, 16])
@torch.no_grad()
def test_w4a4_portable_layer_parity(w4a4_weights, width):
    """Portable LayerKernel with Glimmer 1.5 (4,4,4,4,4,5,5,5) matches ReferenceTarget."""
    weights = w4a4_weights
    config = weights.config
    cache, oracle_cache = (ref.Cache.empty(config, 64, device="cuda") for _ in range(2))
    target = runner.Target(weights, cache, width, (0, 1))
    oracle = ref.ReferenceTarget(weights, oracle_cache, width, target.taps)
    assert all(op.factors == (4, 4, 4, 4, 4, 5, 5, 5) for op in target.layers.mixed_ops)

    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    ids = torch.arange(width, device="cuda")
    target(ids, pos)
    # Recover the exact inputs of both in-place passes without relying on the
    # reference attention's reduction order or quantizing an input twice.
    first, last = weights.layers
    raw = replace(
        last,
        gate_proj=replace(last.gate_proj, input_scale=None),
        up_proj=replace(last.up_proj, input_scale=None),
        down_proj=replace(last.down_proj, input_scale=None),
    )
    plain = layer.Layers(config, (first, raw), cache, width)
    x = ref.rms_norm(modelopt.embedding(ids, weights.embed), config.rms_norm_eps)
    plain(x.clone(), pos)
    norm_in = plain.scratch[0]
    act_out = _before_down(config, weights.layers, x, pos)
    norm, proj_out, *_, act = target.layers.scratch
    for actual, source, scale in (
        (norm, norm_in, last.gate_proj.input_scale),
        (act, act_out, last.down_proj.input_scale),
    ):
        expected = modelopt.quantize_nvfp4_activations(source, scale)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ref_act = torch.nn.functional.silu(last.gate_proj.linear(norm_in)) * last.up_proj.linear(
        norm_in
    )
    torch.testing.assert_close(act_out, ref_act, rtol=2e-2, atol=1e-4)
    torch.testing.assert_close(proj_out, last.down_proj.linear(act_out), rtol=2e-2, atol=1e-4)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits, features = target(ids, pos)
    graph.instantiate()
    names = _graph_names(graph)
    assert sum("mixed_44444555" in name for name in names) == len(weights.layers)

    for start in (0, width, width + 3, 2):
        ids.add_(width)
        pos.fill_(start)
        for kv_cache in (cache, oracle_cache):
            kv_cache.k[:, start:].fill_(torch.nan)
            kv_cache.v[:, start:].fill_(torch.nan)
        graph.replay()
        expected, taps = oracle(ids, pos)
        rows = slice(start, start + width)
        # 4-bit E2M1 thresholds amplify 1-ULP BF16 attention differences more
        # than FP8, especially at the small 512-wide test shape (single-layer
        # W4A4 MLP outputs were already checked tightly above).
        for actual, want in (
            (logits, expected),
            (features, taps),
            (cache.k[:, rows], oracle_cache.k[:, rows]),
            (cache.v[:, rows], oracle_cache.v[:, rows]),
        ):
            actual, want = actual.float(), want.float()
            assert torch.nn.functional.cosine_similarity(actual, want, dim=-1).min() > 0.98
            error = (actual - want).norm(dim=-1)
            assert (error <= 0.04**0.5 * want.norm(dim=-1)).all()
        for now in (cache.k, cache.v):
            assert now[:, start + width :].isnan().all()


@pytest.mark.parametrize("w4a4_mlp", [False, True])
@torch.no_grad()
def test_quantized_7_matrix_draft_layer(requires_sm100_or_sm121, seed_cpu, w4a4_mlp):
    """7-matrix quantized draft layers dispatch to portable LayerKernel and match eager ref."""
    config = DFlash2Config(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=24,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    state = make_dflash2_state(config, device="cuda", quantized=True)
    base = dflash2_weights_from_state_dict(config, state, quantized=True).layers[0]
    h, m = config.hidden_size, config.intermediate_size
    act_scale = 0.005 if w4a4_mlp else None
    projs = replace(
        base,
        gate_proj=_nvfp4_matrix(m, h, device="cuda", weight_scale=0.004, input_scale=act_scale),
        up_proj=_nvfp4_matrix(m, h, device="cuda", weight_scale=0.004, input_scale=act_scale),
        down_proj=_nvfp4_matrix(h, m, device="cuda", weight_scale=0.004, input_scale=act_scale),
    )
    width = config.block_size
    cache = ref.Cache.empty(config, 64, device="cuda")
    stack = layer.Layers(config, (projs,), cache, width)
    expected_factors = (4, 4, 4, 4, 5, 5, 5) if w4a4_mlp else (4, 4, 4, 4, 4, 4, 4)
    assert isinstance(stack.mixed_ops[0], layer.LayerKernel)
    assert stack.mixed_ops[0].factors == expected_factors

    x = torch.randn(width, h, device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    raw_act = _before_down(config, (projs,), x, pos) if w4a4_mlp else None
    stack(x, pos)
    # Down reuses the convolved-input scratch. Reconstruct that input on the
    # layer's exact normalized rows and delta to isolate W4 rounding.
    norm, proj_out, *_, act_out, delta = stack.scratch
    if raw_act is not None:
        expected = modelopt.quantize_nvfp4_activations(raw_act, projs.down_proj.input_scale)
        torch.testing.assert_close(act_out, expected, rtol=0, atol=0)
        act_out = raw_act
    prepared = grouped_conv(
        norm,
        projs.mlp_conv.base_kernel[0],
        delta.view(width, 2, 2, -1)[:, 0],
        width,
        config.conv_group_size,
    )
    ref_act = torch.nn.functional.silu(projs.gate_proj.linear(prepared)) * projs.up_proj.linear(
        prepared
    )
    torch.testing.assert_close(act_out, ref_act, rtol=2e-2, atol=1e-4)
    torch.testing.assert_close(proj_out, projs.down_proj.linear(act_out), rtol=2e-2, atol=1e-4)

    if not w4a4_mlp and hardware(x.device).gb10:
        # Give 32 attention tasks three waves, like the 128 tasks on Spark's 43 CTAs.
        stack.ctas = 11
        check_scale_prefetch_replay(stack, cache, x)


# Glimmer 1.5's input scales: neither reciprocal, the NVFP4 global scale, is a power of two.
@pytest.mark.parametrize("input_scale", [0.0455729179084301, 0.1949404776096344])
@pytest.mark.parametrize(
    "intermediate,sequences,steps",
    # 7 x 7 and 4 x 16 rows: unclamped rows in all but the last MMA group and, on SM100, the
    # loader's register donation; 49 rows also end in a partial group.
    [(1536, None, 16), (256, None, 16), (1536, 7, 7), (1536, 4, 16)],
)
@torch.no_grad()
def test_w4a4_portable_exact_quantization(
    mixed_weights, input_scale, intermediate, sequences, steps
):
    """Portable W4A4 activations match quantize_nvfp4_activations bit for bit, including zero,
    underflowing, subnormal and saturated block scales."""
    torch.manual_seed(17)
    config = mixed_weights.config
    # At K=256 Down has just one packed TMA box. Its other three boxes must be zero.
    config.intermediate_size = intermediate
    block = mixed_weights.layers[0]
    h, m = config.hidden_size, config.intermediate_size
    gate = _nvfp4_matrix(m, h, device="cuda", weight_scale=2**-8, input_scale=input_scale)
    up = _nvfp4_matrix(m, h, device="cuda", weight_scale=2**-8, input_scale=input_scale)
    # Sweep the block scales of each 16-row group of Gate and Up, and so each block of
    # SwiGLU outputs, from zero to values whose block scale saturates.
    levels = torch.logspace(-9, 8, m // 16 - 1, base=2, device="cuda")
    groups = torch.cat((levels.new_zeros(1), levels)).repeat_interleave(16)[:, None]
    for projection in (gate, up):
        projection.weight_scale.copy_(groups.expand_as(projection.weight_scale))
    # Each one-hot Down row reads one quantized activation from every 16-column block. Unit
    # E2M1 and block scales and a power-of-two weight_scale_2 leave only the final BF16
    # rounding of the output scale, as in the reference.
    rows = torch.arange(h, device="cuda")
    cols = (3 * rows + rows % 3) % m
    codes = torch.zeros((h, m // 2), device="cuda", dtype=torch.uint8)
    codes[rows, cols // 2] = (2 << 4 * (cols % 2)).to(torch.uint8)
    down = modelopt.NVFP4(
        codes,
        torch.ones((h, m // 16), device="cuda", dtype=torch.float8_e4m3fn),
        torch.tensor(0.5, device="cuda"),
        torch.tensor(input_scale, device="cuda"),
    )
    test_block = replace(block, gate_proj=gate, up_proj=up, down_proj=down)
    tokens = steps * (sequences or 1)
    cache = ref.Cache.empty(config, steps, device="cuda", sequences=sequences)
    stack = layer.Layers(config, (test_block,), cache, tokens)
    assert stack.mixed_ops[0].factors == (1, 1, 1, 1, 1, 5, 5, 5)
    x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    # Independent slots take int32 positions, as the batch passes them.
    pos = torch.zeros(
        sequences or 1, device="cuda", dtype=torch.int32 if sequences else torch.long
    )
    act = _before_down(config, (test_block,), x, pos, sequences)
    stack(x, pos)

    # Down quantizes the SwiGLU scratch with the same code as Gate and Up.
    rounded, proj = stack.scratch[-1], stack.scratch[1]
    amax = act.float().reshape(-1, 16).abs().amax(-1)
    scale = (amax / down.input_scale / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    assert (amax == 0).any() and ((scale == 0) & (amax > 0)).any()
    assert ((scale > 0) & (scale < 2**-6)).any() and (scale == 448).any()
    expected = modelopt.quantize_nvfp4_activations(act, down.input_scale)
    torch.testing.assert_close(rounded, expected, rtol=0, atol=0)
    expected = (expected[:, cols].float() * (down.weight_scale_2 * down.input_scale)).bfloat16()
    torch.testing.assert_close(proj, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mismatch", ["scale", "partial", "format"])
def test_incompatible_groups_require_unfused_verification(mixed_weights, mismatch):
    first, second, *dense = mixed_weights.layers
    if mismatch == "scale":
        second.k.input_scale.mul_(2)
    elif mismatch == "partial":
        second = replace(second, k=first.k)
    else:
        second = replace(second, up_proj=first.up_proj)
    weights = replace(mixed_weights, layers=(first, second, *dense))
    cache = ref.Cache.empty(weights.config, 16, device=weights.embed.device)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        runner.Target(weights, cache, 16)


@torch.no_grad()
def test_fp8_value_projection(mixed_weights):
    check_fp8_values(mixed_weights.config, mixed_weights.layers[1])


def check_fp8_values(config, block: ref.Layer):
    cache = ref.Cache.empty(config, 16, device=block.input_norm.device)
    rows, width = block.v.weight.shape
    for projection in (block.q, block.k, block.v, block.gate):
        projection.input_scale.fill_(1 / 256)
    block.v.weight_scale.fill_(0.5)
    # Unit RMS keeps the BF16 norm exact. Include E4M3 ties and saturation;
    # different signs across tokens and stripes expose misplaced bytes.
    levels = torch.tensor([0, 1, 17, 33, 272, 304, 448, 512], device="cuda")
    levels = levels.repeat(width // len(levels))
    block.input_norm.copy_(levels / 256 - 1)
    x = torch.randint(2, (16, width)).cuda().bfloat16() * 2 - 1
    # Each V column probes two K positions. The dot and both scales are
    # exact in FP32, so we can check the actual cache, not just similarity.
    v = torch.eye(rows, device="cuda")
    block.v.weight.zero_()
    block.v.weight[:, :rows].copy_(v)
    block.v.weight[:, -rows:].copy_(v.roll(3, dims=1))
    values = x.float() * levels
    codes = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    expected = (codes[:, :rows] + codes[:, -rows:].roll(-3, dims=1)) / 512
    stack = layer.Layers(config, (block,), cache, 16)
    stack(x, torch.zeros(1, dtype=torch.long, device="cuda"))
    torch.testing.assert_close(cache.v[0].flatten(1), expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("width", [7, 16])
@torch.no_grad()
def test_mixed_layer_replay(mixed_weights, width, record_compiles):
    cache, oracle = (
        ref.Cache.empty(mixed_weights.config, 64, device=mixed_weights.embed.device)
        for _ in range(2)
    )
    target = runner.Target(mixed_weights, cache, width, (0, 2))
    listed = set(target.kernels())
    calls = record_compiles(layer)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    ids = torch.arange(width, device="cuda")
    target(ids, pos)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits, features = target(ids, pos)
    graph.instantiate()
    assert calls == listed
    names = _graph_names(graph)
    layers = [name for name in names if "glimmer_layer_target" in name]
    assert len(layers) == len(mixed_weights.layers)
    assert sum("mixed" in name for name in layers) == 2

    # The second replay rejects a suffix. Poison everything outside the
    # accepted prefix, including rows that were valid on the last replay.
    for start in (0, width, width + 1, 2):
        ids.add_(width)
        pos.fill_(start)
        for kv in (oracle, cache):
            kv.k[:, start:].fill_(torch.nan)
            kv.v[:, start:].fill_(torch.nan)
        graph.replay()
        expected, taps = ref.forward_tokens(mixed_weights, oracle, ids, start, taps=target.taps)
        # FP8 thresholds amplify small differences in BF16 inputs. Check
        # both direction and magnitude against the unfused block. A 0.99
        # cosine allows a unit-vector distance of sqrt(0.02); cap relative
        # row error on the same scale so a rescaling alone cannot pass.
        rows = slice(start, start + width)
        for actual, want in (
            (logits, expected),
            (features, taps),
            (cache.k[:, rows], oracle.k[:, rows]),
            (cache.v[:, rows], oracle.v[:, rows]),
        ):
            actual, want = actual.float(), want.float()
            assert torch.nn.functional.cosine_similarity(actual, want, dim=-1).min() > 0.99
            error = (actual - want).norm(dim=-1)
            assert (error <= 0.02**0.5 * want.norm(dim=-1)).all()
        for now in (cache.k, cache.v):
            assert now[:, start + width :].isnan().all()


@pytest.mark.parametrize("width", [1, 16])
@torch.no_grad()
def test_layer_replay(checkpoint, width, record_compiles):  # noqa: F811
    spec = width > 1
    options = driver.ChatOptions(
        "megakernel-spec" if spec else "megakernel",
        max_len=128,
        verify_tokens=width if spec else None,
        reasoning_effort="high",
    )
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    target = model.backend.decode.target if spec else model.backend
    hw = hardware(model.weights.embed.device)
    assert target.layers.op.split_kv == hw.tcgen05
    assert target.layers.ctas == (136 if hw.b200_class else hw.sms)
    hf = (
        MuseGlimmerForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    precise = copy.deepcopy(hf).double()
    ids = torch.arange(width, device="cuda") + 5
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    if spec:
        oracle = ReferenceDFlash(checkpoint / "assistant", model.weights, 128, width)
        positions = torch.arange(width, device="cuda")

    # Within each group of eight MMA rows the token count is dynamic.
    for other_width in [9, 12] if spec else [2, 8]:
        stack = layer.Layers(
            model.weights.config, model.weights.layers, model.cache, other_width, target.taps
        )
        assert stack.kernels() == target.layers.kernels()
    listed = set(model.backend.kernels())
    binding = target.prefill_binding
    prefill = set(binding.kernels()) if binding is not None else set()
    assert prefill <= listed
    calls = record_compiles(layer, mlp, commit_kv)
    cursor = pos.int()

    def step():
        logits, taps = target(ids, cursor)
        proposal = model.drafter.logits(ids[:1], pos) if spec else None
        if spec:
            model.drafter.commit(taps, positions, last=pos)
        return logits, taps, proposal

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    assert calls == listed - prefill
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        logits, taps, proposal = step()
    g.instantiate()
    for offset in [12, 39]:
        ids.add_(offset)
        model.cache.k.fill_(torch.nan)
        model.cache.v.fill_(torch.nan)
        g.replay()
        eager = hf(ids[None], output_hidden_states=True)
        high = precise(ids[None], output_hidden_states=True)
        assert_bf16_accuracy(logits, eager.logits[0], high.logits[0])
        for j, i in enumerate(target.taps):
            assert_bf16_accuracy(
                taps[:, j], eager.hidden_states[i + 1][0], high.hidden_states[i + 1][0]
            )
        if spec:
            expected = oracle.logits(ids[:1], pos)
            assert torch.isfinite(proposal).all()
            assert torch.nn.functional.cosine_similarity(proposal, expected).min() > 0.999
    names = _graph_names(g)
    if spec:
        assert "glimmer_commit_context" in names[-2] and "commit_kv" in names[-1]
        # One launch per noise layer replaces the PyTorch denoiser.
        drafts = sum("glimmer_layer_draft" in name for name in names)
        assert drafts == len(model.drafter.weights.layers)
        assert not any("grouped_conv" in name or "sliding_attn" in name for name in names)
    hits = [i for i, name in enumerate(names) if "glimmer_layer_target" in name]
    assert len(hits) == len(model.weights.layers) == hits[-1] - hits[0] + 1


@torch.no_grad()
def test_fused_draft_replays_with_rejection_and_window_rewind(checkpoint):  # noqa: F811
    width = 16
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=width)
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    draft = model.drafter
    oracle = ReferenceDFlash(checkpoint / "assistant", model.weights, 128, width)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    anchor = torch.tensor([17], device="cuda")
    features = model.weights.embed.new_empty(
        (width, len(draft.taps), model.weights.config.hidden_size)
    )
    offsets = torch.arange(width, device="cuda")

    def step():
        logits = draft.logits(anchor, pos)
        draft.commit(features, pos + offsets, last=pos)
        return logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        features.zero_()
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits = step()
    graph.instantiate()
    names = _graph_names(graph)
    assert draft.layers is not None
    assert sum("glimmer_layer_draft" in name for name in names) == len(draft.weights.layers)
    assert not any("grouped_conv" in name or "sliding_attn" in name for name in names)
    # Reject partial blocks, cross the 24-token window, then rewind into the prefix.
    for start in (0, 16, 19, 33, 45, 21):
        pos.fill_(start)
        anchor.add_(1)
        features.normal_()
        for cache in (draft.cache, oracle.cache):
            cache.k[:, start:].fill_(torch.nan)
            cache.v[:, start:].fill_(torch.nan)
        graph.replay()
        expected = oracle.logits(anchor, pos)
        assert torch.nn.functional.cosine_similarity(logits, expected).min() > 0.999
        oracle.commit(features, pos + offsets)


NAN_SCALE = 0x7F  # An E4M3 NaN: a decoded row of NaNs.


def fill_history(caches: tuple[ref.Cache, ref.Cache], start: int) -> None:
    """Give an NVFP4 cache and its BF16 twin the same random history before ``start``, the
    twin's NVFP4 layers as their exact values, and unreadable rows from ``start`` on."""
    nvfp4, bf16 = caches
    for i in range(len(nvfp4.where)):
        fmt, *stored = nvfp4.layer(i)
        for store, twin in zip(stored, (bf16.k[i], bf16.v[i]), strict=True):
            twin.normal_()
            twin[start:] = torch.nan
            if fmt == BF16:
                store.copy_(twin)
                continue
            new = quantize_nvfp4_kv(twin[:start])
            store.codes[:start], store.scales[:start] = new.codes, new.scales
            store.codes[start:].random_(0, 256)
            store.scales[start:].view(torch.uint8).fill_(NAN_SCALE)
            twin[:start] = dequantize_nvfp4_kv(new)


def nvfp4_rows(store: NVFP4Planes, rows: slice) -> NVFP4Planes:
    return store.map(lambda t: t[rows])


def assert_planes_equal(actual: NVFP4Planes, expected: NVFP4Planes) -> None:
    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.scales.view(torch.uint8), expected.scales.view(torch.uint8))


def assert_direction_and_scale(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Rows within a 0.99 cosine of ``expected`` and the matching relative distance."""
    actual, expected = actual.float(), expected.float()
    assert torch.nn.functional.cosine_similarity(actual, expected, dim=-1).min() > 0.99
    assert ((actual - expected).norm(dim=-1) <= 0.02**0.5 * expected.norm(dim=-1)).all()


def assert_as_close_as(
    actual: torch.Tensor,
    expected: torch.Tensor,
    control: torch.Tensor,
    control_expected: torch.Tensor,
    factor: float,
) -> None:
    """``actual``'s widest row distance from its oracle is within ``factor`` times that of
    ``control`` from its own, plus one BF16 rounding."""
    error = (actual.float() - expected.float()).norm(dim=-1).max()
    baseline = (control.float() - control_expected.float()).norm(dim=-1).max()
    slack = torch.finfo(torch.bfloat16).eps * expected.float().norm(dim=-1).max()
    assert error <= factor * baseline + slack, (error, baseline, slack)


def hybrid(weights: ref.Weights) -> ref.Weights:
    """The tiny target with NoPE full attention on its second and last layers."""
    config = copy.deepcopy(weights.config)
    config.layer_types = ["sliding_attention", "full_attention"] * 2
    config.layer_rope_theta = [500000.0, 0] * 2
    return replace(weights, config=config)


def test_bf16_kv_binds_only_compact_and_aligned():
    """Every 128-channel BF16 head must start on a 16-byte boundary in a compact plane."""
    storage = torch.empty(1 + 4 * 2 * 128, dtype=torch.bfloat16)
    plane = storage[:-1].view(4, 2, 128)
    assert layer._kernel_kv(plane).data_ptr() == storage.data_ptr()
    with pytest.raises(ValueError, match="contiguous"):
        layer._kernel_kv(plane[::2])
    with pytest.raises(ValueError, match="16-byte aligned"):
        layer._kernel_kv(storage[1:].view(4, 2, 128))


def test_nvfp4_kv_planes_bind_only_compact_and_aligned():
    """The kernels compile for compact planes with 16- and 8-byte aligned bases: a strided or
    offset view raises instead of reading misaligned rows."""
    codes = torch.zeros(4, 3, 2, 64, dtype=torch.uint8)
    scales = torch.zeros(4, 3, 2, 8, dtype=torch.float8_e4m3fn)
    kv_codes, kv_scales = layer._kernel_kv(NVFP4Planes(codes, scales))
    assert kv_codes.shape == (4, 3, 128) and kv_scales.dtype == torch.uint8
    for view in (
        NVFP4Planes(codes[:, ::2], scales[:, ::2]),
        NVFP4Planes(torch.zeros(8 + codes.numel(), dtype=torch.uint8)[8:].view_as(codes), scales),
        NVFP4Planes(codes, torch.zeros(4 + scales.numel()).to(scales.dtype)[4:].view_as(scales)),
    ):
        with pytest.raises(ValueError, match="aligned"):
            layer._kernel_kv(view)


def test_nvfp4_kv_planes_bind_as_views_of_the_cache():
    """A kernel appends through what binds, so that aliases the cache's planes. Planes with
    padding between their heads flatten only as copies: they raise."""
    codes = torch.zeros(4, 3, 2, 64, dtype=torch.uint8)
    scales = torch.zeros(4, 3, 2, 8, dtype=torch.float8_e4m3fn)
    for rows in (slice(None), slice(2, None)):
        kv_codes, kv_scales = layer._kernel_kv(NVFP4Planes(codes[rows], scales[rows]))
        kv_codes.fill_(0x21)
        kv_scales.fill_(3)
        assert (codes[rows] == 0x21).all() and (scales[rows].view(torch.uint8) == 3).all()
        codes.zero_()
        scales.zero_()
    padded_codes = torch.zeros(4, 3, 2, 80, dtype=torch.uint8)[..., :64]
    padded_scales = torch.zeros(4, 3, 2, 16, dtype=torch.float8_e4m3fn)[..., :8]
    for planes in (
        NVFP4Planes(padded_codes, scales),
        NVFP4Planes(codes, padded_scales),
        NVFP4Planes(padded_codes, padded_scales),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            layer._kernel_kv(planes)


@pytest.mark.parametrize("allocate", [paged_kv, dynamic_kv])
@pytest.mark.parametrize("rows", [16384, 1000])
def test_kv_planes_on_kv_pages_bind(requires_cuda, allocate, rows):
    """Every layer of a mixed cache on a page pool, solo or one slot of a batch, has the base
    alignment the kernels compile for, whether its rows fill whole pages (16384) or not."""
    device = current_device()
    config = ref.MuseGlimmerTextConfig(num_hidden_layers=8, head_dim=128, num_key_value_heads=2)
    with allocate(device) as pool:
        caches = [
            ref.Cache.empty(config, rows, device=device, sequences=n, kv=NVFP4) for n in (None, 3)
        ]
    for cache in (caches[0], caches[1], caches[1].slot(2)):
        stores = [store for i in range(8) for store in cache.layer(i)[1:]]
        bound = [layer._kernel_kv(store) for store in stores]
        assert sum(isinstance(kv, tuple) for kv in bound) == 4  # K and V of layers 3 and 7
        for kv in bound:
            for plane in kv if isinstance(kv, tuple) else (kv,):
                assert plane.untyped_storage().data_ptr() in pool.regions


@pytest.mark.parametrize("width", [1, 16])
@torch.no_grad()
def test_nvfp4_kv_layer_replay(checkpoint, width, record_compiles):  # noqa: F811
    """A portable stack on an NVFP4 cache launches NVFP4 kernels only for full attention, which
    store exactly the BF16 stack's own K/V rows quantized and decode against the oracle."""
    weights = hybrid(ref.load_weights(checkpoint, device="cuda"))
    config = weights.config
    capacity = 64
    caches = (
        ref.Cache.empty(config, capacity, device="cuda", kv=NVFP4),
        ref.Cache.empty(config, capacity, device="cuda"),
    )
    targets = [runner.Target(weights, cache, width) for cache in caches]
    ops = targets[0].layers.mixed_ops
    assert [op.kv for op in ops] == [BF16, NVFP4] * 2
    assert ops[0] is targets[0].layers.op and ops[0].get_name() == targets[1].layers.op.get_name()
    assert "_kvnvfp4" in ops[1].get_name() and ops[1] is ops[3]
    listed = set(targets[0].kernels())
    assert len(listed) == 2
    calls = record_compiles(layer)
    ids = torch.arange(width, device="cuda") + 5
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    graphs = []
    for target in targets:
        target(ids, pos)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            outputs = target(ids, pos)
        graph.instantiate()
        graphs.append((graph, outputs))
    assert calls <= listed | set(targets[1].kernels())
    names = [n for n in _graph_names(graphs[0][0]) if "glimmer_layer" in n]
    assert ["_kvnvfp4" in n for n in names] == [False, True] * 2

    for start in (0, width, 37, capacity - width):
        ids.add_(11)
        pos.fill_(start)
        fill_history(caches, start)
        expected, _ = ref.forward_tokens(weights, copy.deepcopy(caches[0]), ids, start)
        for graph, _ in graphs:
            graph.replay()
        logits, _ = graphs[0][1]
        rows = slice(start, start + width)
        nvfp4, bf16 = caches
        # The first layers see the same input: the sliding layer's rows match bit for bit,
        # and the first full-attention layer stores the BF16 kernel's rows quantized.
        assert torch.equal(nvfp4.layer(0)[1][rows], bf16.k[0, rows])
        for store, twin in zip(nvfp4.layer(1)[1:], (bf16.k[1], bf16.v[1]), strict=True):
            assert_planes_equal(nvfp4_rows(store, rows), quantize_nvfp4_kv(twin[rows]))
        for i in (1, 3):
            for store in nvfp4.layer(i)[1:]:
                tail = store.scales[start + width :].view(torch.uint8)
                assert (tail == NAN_SCALE).all()  # never written
        # Attention over the codes is exact (test_glimmer_layer_attention), but a code that
        # rounds the other way on a BF16 tie in K or V amplifies projection rounding.
        assert_direction_and_scale(logits, expected)
