"""One graph per projection, including the same graph's empty and ragged replays."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import (
    chat,
    modelopt,
    packing,
    prefill,
    prefill_gemm,
    prefill_projections,
    ref,
)
from mega_decode.megakernel import kv_cache
from mega_decode.megakernel.device import Hardware, capture_graph, current_device, hardware

from .test_glimmer_layer import _graph_names, _nvfp4_matrix
from .test_glimmer_modelopt import assert_projection_accuracy


def assert_native_accuracy(x, weight, actual):
    """Pointwise FP64 yardstick for this seeded stress, including cancellation.

    D is one FP32 unit roundoff times the absolute dot product. Allow one D
    above the unavoidable BF16 rounding error, and at most 0.1 D regression
    vs the BF16 product kernel. These are empirical bounds, not a guarantee
    on arbitrary operands. The final BF16 ULP alone can dwarf D.
    """
    a = modelopt.quantize_nvfp4_activations(x, weight.input_scale).double()
    b = weight.block_values().double()
    scale = weight.weight_scale_2.double() * weight.input_scale.double()
    precise = (a @ b.T) * scale
    d = (a.abs() @ b.abs().T) * (scale * 2**-24)
    nearest = precise.bfloat16()
    # A cast via FP32 can double-round at a BF16 midpoint.
    direction = torch.where(nearest.double() < precise, torch.inf, -torch.inf).bfloat16()
    neighbour = torch.nextafter(nearest, direction)
    floor = torch.minimum((nearest - precise).abs(), (neighbour - precise).abs())
    error = (actual - precise).abs()
    previous = (weight.linear(x) - precise).abs()
    assert (error <= floor + d).all()
    assert (error <= previous + 0.1 * d).all()


@pytest.mark.parametrize(
    "n,k,act,native",
    [
        (4096, 6656, None, False),
        (256, 6656, None, False),
        (6656, 4096, None, False),
        (19968, 6656, 0.017, False),
        (6656, 19968, 0.043, False),
        (6656, 33280, None, False),
        (1024, 6656, None, False),
        (19968, 6656, 0.017, True),
        (6656, 19968, 0.043, True),
    ],
)
def test_live_prefix(seed_torch, record_compiles, n, k, act, native):
    device = current_device()
    capacity = prefill_gemm.CAPACITY
    weight = _nvfp4_matrix(n, k, device=device, input_scale=act)
    live = torch.full((1,), capacity, dtype=torch.int32, device=device)
    if act is not None and not native:
        # A signed block scale forces BF16 products even on a W4A4 matrix.
        weight.weight_scale[0, 0] = -1.0
    projections = prefill_projections.Projections([weight], live)
    x = torch.randn((capacity, k), dtype=torch.bfloat16, device=device)
    full = projections.linear(x, weight)
    if native:
        assert_native_accuracy(x, weight, full)
    else:
        # Check BF16 products against FP64 over all feature tiles.
        operand = x[:17]
        scale = weight.weight_scale_2.double()
        if weight.input_scale is not None:
            operand = modelopt.quantize_nvfp4_activations(operand, weight.input_scale)
            scale = scale * weight.input_scale.double()
        precise = (operand.double() @ weight.block_values().double().T) * scale
        assert_projection_accuracy(full[:17], precise)
        # The large tile uses the same ascending K order, unlike the short tile.
        assert torch.equal(full.view(torch.int16), weight.linear(x).view(torch.int16))
    check_live_prefix(projections, weight, x, full, record_compiles)


def test_bf16_binding_requires_whole_aligned_tiles(monkeypatch):
    # Real CPU storage makes pointer alignment observable, unlike FakeTensor.
    monkeypatch.setattr(prefill_projections, "hardware", lambda _: Hardware((10, 3), 152, 232448))
    plain = torch.empty(256, 6656, dtype=torch.bfloat16)
    packed = packing.pack_projection(plain)
    invalid = [
        plain.T,
        plain[:, :-256],
        plain.new_empty(plain.numel() + 1)[1:].view_as(plain),
        plain.half(),
        plain.to("meta"),
        plain.new_empty(256, 6656 + 64),
        plain[:64],
        packed.view(26, 4, 128, 128),
    ]
    live = torch.zeros(1, dtype=torch.int32)
    bound = prefill_projections.Projections([plain, packed, *invalid], live)
    assert set(bound.args) == {plain, packed}


@pytest.mark.parametrize("storage", ["plain", "packed"])
@pytest.mark.parametrize(
    "n,k",
    [
        (4096, 6656),
        (256, 6656),
        (6656, 4096),
        (19968, 6656),
        (6656, 19968),
        (6656, 33280),
        (1024, 6656),
    ],
)
def test_bf16_live_prefix(seed_torch, record_compiles, n, k, storage):
    device = current_device()
    capacity = prefill_gemm.CAPACITY
    plain = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    weight = packing.pack_projection(plain) if storage == "packed" else plain
    live = torch.full((1,), capacity, dtype=torch.int32, device=device)
    projections = prefill_projections.Projections([weight], live)
    x = torch.randn((capacity, k), dtype=torch.bfloat16, device=device)
    full = projections.linear(x, weight)
    assert_projection_accuracy(full[:17], x[:17].double() @ plain.double().T)
    if storage == "packed":
        unpacked = prefill_projections.Projections([plain], live).linear(x, plain)
        assert torch.equal(full.view(torch.int16), unpacked.view(torch.int16))
    check_live_prefix(projections, weight, x, full, record_compiles)


def check_live_prefix(projections, weight, x, full, record_compiles):
    device, capacity, live = x.device, len(x), projections.live
    reference = full.view(torch.int16)
    calls = set(projections.kernels())
    observed = record_compiles(prefill_gemm)

    def project():
        return projections.linear(x, weight)

    graph, out = capture_graph(device, project, project)
    for count in (1, 15, 16, 17, 1024):
        live.fill_(count)
        short = projections.linear(x[:count], weight)
        assert torch.equal(short.view(torch.int16), reference[:count])
    assert calls == observed
    for count in (capacity, 0, 1, 15, 16, 17, 64, 255, 256, 257, 1024, 1025, 1217, 2047):
        live.fill_(count)
        out.fill_(torch.nan)
        for _ in range(10):
            graph.replay()
        assert torch.equal(out[:count].view(torch.int16), reference[:count])
        assert out[count:].isnan().all()

    # Move the same row between strips. Neither a live neighbour nor an unfilled
    # row may affect its result, including after the TMA descriptors were reused.
    row = x[0].clone()
    x[::2] = torch.nan
    x[1::2] = torch.inf
    for count in (1, 17, 256, 257, 1024, 2048):
        live.fill_(count)
        x[count - 1].copy_(row)
        graph.replay()
        assert torch.equal(out[count - 1].view(torch.int16), reference[0])
        x[count - 1].fill_(-torch.inf)


def test_short_resumes_use_full_chunk_rounding(seed_torch):
    device = current_device()
    weight = _nvfp4_matrix(4096, 6656, device=device)
    binding = prefill.Binding(device, [("q", weight)], hardware(device))
    x = torch.randn((chat.CHUNK, 6656), dtype=torch.bfloat16, device=device)

    def project(rows):
        kernels = binding.begin(0, rows)
        return kernels.linear(x[:rows], weight)

    full = project(chat.CHUNK)
    precise = (x[:17].double() @ weight.block_values().double().T) * weight.weight_scale_2.double()
    for rows in (1, 15, 16, 17):
        short = project(rows)
        assert torch.equal(short.view(torch.int16), full[:rows].view(torch.int16))
        assert_projection_accuracy(short, precise[:rows])


def test_gate_and_up_share_one_encoding_only_for_equal_scales(seed_torch, record_compiles):
    device = current_device()
    config = MuseGlimmerTextConfig(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        layer_rope_theta=[500000.0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    matrices = {
        field: _nvfp4_matrix(
            n, k, device=device, input_scale=0.017 if name.startswith("mlp.") else None
        )
        for name, (field, n, k) in ref._projections(config).items()
    }
    norm = torch.ones(config.hidden_size, device=device, dtype=torch.bfloat16)
    layer = ref.Layer(norm, norm, norm, norm, **matrices)
    embed = torch.randn((128, config.hidden_size), dtype=torch.bfloat16, device=device)
    weights = ref.Weights(config, embed, embed, (layer,), norm)
    # A local BF16 assistant must not disable native products in the target.
    binding = prefill.bind(weights, SimpleNamespace(fc=embed, layers=()))
    cache = ref.Cache.empty(config, 17, device=device)
    bound = binding.projections
    calls = set(bound.kernels())
    observed = record_compiles(prefill_gemm)
    logits = prefill.prompt(
        weights, cache, list(range(17)), 0, chunk_size=17, taps=(), commit=None, binding=binding
    )
    assert logits.isfinite().all()
    kernels = binding.begin(0, 1)
    x = torch.randn((1, config.hidden_size), dtype=torch.bfloat16, device=device)
    # The target-only prompt above does not launch the BF16 assistant projection.
    assert kernels.linear(x, embed).isfinite().all()
    assert calls == observed

    kernels.mlp(x, layer)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        out = kernels.mlp(x, layer)
    graph.instantiate()
    graph.replay()
    # One shared input and one after SwiGLU, including for a one-row suffix.
    assert sum("glimmer_prefill_w4a4_encode" in name for name in _graph_names(graph)) == 2
    gate, up = (bound.linear(x, w) for w in (layer.gate_proj, layer.up_proj))
    expected = bound.linear(binding.rows.swiglu(gate, up), layer.down_proj)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))

    other = replace(layer.up_proj, input_scale=layer.up_proj.input_scale * 2)
    custom = replace(layer, up_proj=other)
    separate = prefill.bind(replace(weights, layers=(custom,)), None).projections
    separate.live.fill_(1)
    # Both a different bound scale and an unbound up projection need their
    # own input rounding, not an accidental reuse of gate's packed codes.
    for group in (separate, bound):
        actual = group.mlp(x, custom, swiglu=binding.rows.swiglu)
        expected = ref.mlp(x, custom, linear=group.linear, swiglu=binding.rows.swiglu)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_signed_weight_scale_needs_bf16_products(seed_torch):
    device = current_device()
    weight = _nvfp4_matrix(128, 256, device=device, input_scale=0.01)
    weight.weight_scale[0, 0] = -1.0
    live = torch.tensor([17], dtype=torch.int32, device=device)
    group = prefill_projections.Projections([weight], live)
    x = torch.randn((17, 256), dtype=torch.bfloat16, device=device)
    assert torch.equal(group.linear(x, weight), weight.linear(x))


@pytest.mark.parametrize("input_scale", [1.0, 1 / 64, 0.017, 0.043])
def test_quantize_only_live_blocks(seed_torch, input_scale):
    # Exact ties, negative zero and scales rounding to zero exercise the sign
    # and rounding boundaries independently of cancellation in the dot product.
    device = current_device()
    x = torch.randn((17, 512), device=device, dtype=torch.bfloat16)
    x[0, :16] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5],
        device=device,
    )
    x[1].mul_(2**-24)
    x[2, :3] = x.new_tensor([0.0439453125, 0.03662109375, -0.03662109375])
    x[2, 3:16] = 0
    x[3].mul_(2**16)  # Both scale and code saturation.
    x[4].mul_(2**-7)
    scale = torch.tensor(input_scale, device=device)
    live = torch.tensor([16], device=device, dtype=torch.int32)
    expected = modelopt.quantize_nvfp4_activations(x, scale)
    out = torch.full_like(x, torch.nan)
    op = prefill_gemm.Activations.get_or_build()
    prefill_gemm.compile_activations(op, hardware(device).gpu_arch)(x, scale.view(1), live, out)
    assert torch.equal(out[:16].view(torch.int16), expected[:16].view(torch.int16))
    assert out[16].isnan().all()

    # The stock quantizer exposes block values only. Derive the two byte
    # planes independently, including +0 for a zero scale or an input -0.
    values = x[:16].float().unflatten(1, (-1, 16)) * (scale.new_ones(()) / scale)
    sf = (values.abs().amax(-1) / scale.new_full((), 6.0)).clamp(0, 448).to(torch.float8_e4m3fn)
    denom = sf.float().unsqueeze(-1)
    scaled = torch.where(denom == 0, 0.0, values / denom)
    codes = kv_cache.round_e2m1(scaled.clamp(-6, 6) + 0.0).flatten(1)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    raw = torch.full((17, 256), 0xFF, device=device, dtype=torch.uint8)
    blocks = torch.full((17, 32), 0xFF, device=device, dtype=torch.uint8)
    op = prefill_gemm.Activations.get_or_build(native=True)
    prefill_gemm.compile_activations(op, hardware(device).gpu_arch)(
        x, scale.view(1), live, (raw.view(torch.bfloat16), blocks)
    )
    assert torch.equal(raw[:16], packed)
    assert torch.equal(blocks[:16], sf.view(torch.uint8))
    assert (raw[16] == 0xFF).all() and (blocks[16] == 0xFF).all()
    planes = kv_cache.NVFP4Planes(raw[:16], blocks[:16].view(torch.float8_e4m3fn))
    qdq = kv_cache.dequantize_nvfp4_kv(planes)
    assert torch.equal(qdq.view(torch.int16), expected[:16].view(torch.int16))
