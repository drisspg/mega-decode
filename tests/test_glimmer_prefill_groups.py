"""Compare grouped projections with single-width launches on the device under test."""

import struct
from dataclasses import replace

import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from attn_gym.warpdrive.cache.jit import EXPORT_FUNCTION_NAME
from cuda.bindings import driver as cuda
from cutlass import BFloat16, cute

from mega_decode.glimmer import packing, prefill, prefill_gemm, prefill_rows, ref
from mega_decode.glimmer.dims import H
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import current_device, hardware

from .test_glimmer_layer import _graph_names
from .test_glimmer_prefill_graph import _models
from .test_megakernel_code_prefetch import _embedded_cubin


@pytest.fixture(params=["plain", "packed", "nvfp4"])
def target(request, seed_torch):
    weights, _ = _models(request.param == "nvfp4")
    layer = weights.layers[0]
    fields = ref._projections(weights.config).values()
    if request.param == "packed":
        layer = replace(
            layer,
            **{name: packing.pack_projection(getattr(layer, name)) for name, _, _ in fields},
        )
    elif request.param == "nvfp4":
        # A single postscale shared across the group would produce wrong results.
        for i, (name, _, _) in enumerate(fields):
            getattr(layer, name).weight_scale_2.fill_(0.011 + i * 0.003)
    return replace(weights, layers=(layer, layer))


def check_replay(binding, x, run, expected, planes=1):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    run()
    with torch.cuda.graph(graph):
        outputs = run()
    graph.instantiate()
    capacity = len(x)
    for live in (capacity, 0, 1, 15, 16, 17, 64, 169, 255, 256, 257, 512, 1024, 2047):
        binding.begin(capacity - live, live)
        for out in outputs:
            out.fill_(torch.nan)
        for _ in range(3):
            graph.replay()
        for out, want in zip(outputs, expected, strict=True):
            assert torch.equal(out[:live].view(torch.int16), want[:live].view(torch.int16))
            assert out[live:].isnan().all()

    row = x[0].clone()
    x.fill_(torch.nan)
    for live in (1, 17, 257, capacity):
        x[live - 1].copy_(row)
        binding.begin(3072, live)
        graph.replay()
        for out, want in zip(outputs, expected, strict=True):
            assert torch.equal(out[live - 1].view(torch.int16), want[0].view(torch.int16))
        x[live - 1].fill_(torch.nan)

    # Each CTA in strip zero writes a clipped descriptor per input plane,
    # even though K/V tile numbers repeat and a pair visits two products.
    slots = binding.projections.slots
    slots.zero_()
    binding.begin(0, 1)
    graph.replay()
    tiles = sum(t.shape[1] for t in expected) // prefill_gemm.M
    assert slots.any(dim=1).sum().item() == planes * tiles
    return graph


def test_attention_fanout(target):
    binding = prefill.bind(target, None)
    layer = target.layers[0]
    x = target.norm.new_empty(prefill.CAPACITY, target.config.hidden_size).normal_()
    singles = binding.begin(0, len(x)).linear
    expected = ref.attention_inputs(x, layer, linear=singles)

    def run():
        return binding.bound.attention_inputs(x, layer)

    # At N=8,704 the K/V MMA strip grows from 64 to 256 rows. Bitwise
    # equality across widths is observed on GB300, not guaranteed by the MMA.
    graph = check_replay(binding, x, run, expected)
    (launch,) = _graph_names(graph)
    assert "_fanout_" in launch


def test_unbindable_attention_weight_only_splits_its_layer(seed_torch, monkeypatch):
    weights, _ = _models(False)
    first, other = weights.layers
    other = replace(other, v=other.v.T.contiguous().T)
    logs = []
    monkeypatch.setattr(prefill, "_report_projections", logs.append)
    binding = prefill.bind(replace(weights, layers=(first, other)), None)
    assert "attention fan-out 1/2 layers" in logs[0]
    ops = binding.begin(0, 17)
    x = weights.norm.new_empty(17, weights.config.hidden_size).normal_()
    for layer in (first, other):
        actual = ops.attention_inputs(x, layer)
        expected = ref.attention_inputs(x, layer, linear=ops.linear)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_unsupported_groups_are_rejected_before_compile():
    with pytest.raises(ValueError, match="fan-out"):
        prefill_gemm.NativeGemm((256, 256), H)
    with pytest.raises(ValueError, match="SwiGLU"):
        prefill_gemm.Gemm((256,), H, prefill_gemm.SwiGLU)
    with pytest.raises(ValueError, match="fan-out"):
        prefill_gemm.Dense((256, 256), H, False, prefill_gemm.SwiGLU)


@cute.kernel
def _silu_kernel(x, out):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    out[i] = prefill_gemm.silu_bf16(x[i])


@cute.jit
def _silu(x, out, stream: cuda.CUstream):
    _silu_kernel(x, out).launch(grid=(512, 1, 1), block=(128, 1, 1), stream=stream)


def test_silu_on_every_bf16_input(requires_blackwell):
    device = current_device()
    fake = make_fake_compact_tensor(BFloat16, (65536,))
    fn = compile_tvm_ffi(
        _silu, fake, fake, name="glimmer_epilogue_silu", gpu_arch=hardware(device).gpu_arch
    )
    x = torch.arange(65536, device=device).short().view(torch.bfloat16)
    actual = torch.empty_like(x)
    fn(x, actual)
    meta = torch.tensor([0, 4], dtype=torch.int32, device=device)
    rows = prefill_rows.Rows(meta, torch.ones(64, device=device))
    padded = x.new_zeros((4, prefill_rows.MLP))
    padded.flatten()[:65536].copy_(x)
    gate = rows.swiglu(padded, torch.ones_like(padded)).flatten()[:65536]
    assert torch.equal(actual.view(torch.int16), gate.view(torch.int16))
    assert torch.equal(actual.isnan(), x.isnan() | x.isneginf())
    assert torch.equal(actual.isposinf(), x.isposinf())
    assert torch.equal(actual[x == 0].signbit(), x[x == 0].signbit())
    tail_mask = (x >= -96.5) & (x <= -89)
    tail = actual[tail_mask]
    assert tail.numel() == 16 and (tail == 0).all() and tail.signbit().all()

    # A BF16 ULP is 2^(floor(log2(abs(y))) - 7), floored at the subnormal
    # spacing. Both FP32 formulas overflow exp(-x) on the tail above.
    finite = x.isfinite()
    z = x[finite].double()
    precise = z / (1 + torch.exp(-z))
    ulp = torch.exp2(torch.log2(precise.abs()).floor().clamp_min(-126) - 7)
    bound = torch.where(tail_mask[finite], 2e-37, ulp)
    assert ((actual[finite].double() - precise).abs() <= bound).all()


def test_paired_drain_matches_separate_products_and_row_gate(target):
    binding = prefill.bind(target, None)
    layer = target.layers[0]
    x = target.norm.new_empty(prefill.CAPACITY, H).normal_()
    x[1].zero_()
    x[2].fill_(torch.finfo(x.dtype).tiny / 2)
    x[3].mul_(2**16)
    x[4].copy_(-x[0])
    x[5, ::2] = 0.46875
    x[5, 1::2] = -0.46875
    singles = binding.begin(0, len(x)).linear
    gate, up = singles(x, layer.gate_proj), singles(x, layer.up_proj)
    expected = binding.rows.swiglu(gate, up)
    p = binding.projections
    group = p.groups[layer.gate_proj, layer.up_proj]

    def run():
        return p.project(p.encode(x, group), group)

    planes = 1 if isinstance(layer.gate_proj, torch.Tensor) else 2  # Native codes and scales.
    graph = check_replay(binding, x, run, (expected,), planes=planes)
    assert sum("_swiglu" in name for name in _graph_names(graph)) == 1


@pytest.mark.parametrize("signed", [False, True], ids=["unequal-input-scales", "signed-scale"])
def test_incompatible_scale_splits_only_its_pair(seed_torch, monkeypatch, signed):
    weights, _ = _models(True)
    first, second = weights.layers
    up = second.up_proj
    if signed:
        up = replace(up, weight_scale=up.weight_scale.clone())
        up.weight_scale.view(torch.uint8)[0, 0] = 128  # Even -0 is a signed E4M3 scale.
    else:
        up = replace(up, input_scale=up.input_scale * 2)
    second = replace(second, up_proj=up)
    logs = []
    monkeypatch.setattr(prefill, "_report_projections", logs.append)
    binding = prefill.bind(replace(weights, layers=(first, second)), None)
    assert binding.capturable and "paired SwiGLU 1/2 layers" in logs[0]
    ops = binding.begin(0, 17)
    x = weights.norm.new_empty(prefill.CAPACITY, H).normal_()
    for layer in (first, second):
        expected = ref.mlp(x, layer, linear=ops.linear, swiglu=binding.rows.swiglu)
        actual = binding.bound.mlp(x, layer)
        assert torch.equal(actual[:17].view(torch.int16), expected[:17].view(torch.int16))


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a"])
def test_paired_drain_keeps_the_gate_off_the_stack(arch, tmp_path):
    widths = (prefill_rows.MLP,)
    ops = [
        prefill_gemm.NativeGemm(widths, H, prefill_gemm.SwiGLU, **STRICT_CHECKS),
        *(
            prefill_gemm.Dense(widths, H, packed, prefill_gemm.SwiGLU, **STRICT_CHECKS)
            for packed in (False, True)
        ),
    ]
    for op in ops:
        compiled = prefill_gemm.compile_gemm.__wrapped__(op, arch)
        obj = tmp_path / f"{op.get_name()}.o"
        compiled.export_to_c(object_file_path=str(obj), function_name=EXPORT_FUNCTION_NAME)
        cubin = _embedded_cubin(obj.read_bytes())
        # Global .nv.info SVAL records: format, attribute, byte size, symbol, value.
        # Check the assembler's actual frame and minimum stack sizes in the TVM object.
        info = cubin.get_section_by_name(".nv.info").data()
        records = list(struct.iter_unpack("<BBHII", info))
        for attr in (0x11, 0x12):  # EIATTR_FRAME_SIZE, EIATTR_MIN_STACK_SIZE
            sizes = [v for fmt, a, n, _, v in records if (fmt, a, n) == (4, attr, 8)]
            assert sizes and not any(sizes), (op.get_name(), sizes)
