"""NVFP4 KV storage is checked bit for bit against exact rational arithmetic, and a layered cache
must account for every byte of its BF16 and NVFP4 groups."""

from fractions import Fraction

import numpy as np
import pytest
import torch

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.formats import BF16, KV_BLOCK, KV_FORMATS, NVFP4
from mega_decode.megakernel.kv_cache import (
    KVGroup,
    LayeredKV,
    NVFP4Planes,
    bytes_per_token,
    dequantize_nvfp4_kv,
    fake_quant_kv,
    quantize_nvfp4_kv,
)

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Every finite non-negative E4M3 value by its byte: subnormals m * 2^-9, then (1 + m / 8) 2^(e - 7).
E4M3 = [
    Fraction(b & 7, 512) if b < 8 else (1 + Fraction(b & 7, 8)) * Fraction(2) ** ((b >> 3) - 7)
    for b in range(127)
]


def nearest_even(x: Fraction, values) -> int:
    """The index of the value nearest x, of two equally near the even index."""
    return min(range(len(values)), key=lambda i: (abs(Fraction(values[i]) - x), i % 2))


def reference(block: np.ndarray) -> tuple[list[int], int]:
    """(16 E2M1 codes, the E4M3 scale byte) of one fp32 block, rounding each fp32 result once."""
    m = np.abs(block).max()
    scale = nearest_even(min(Fraction(float(m / np.float32(6.0))), Fraction(448)), E4M3)
    if scale == 0:
        return [0] * KV_BLOCK, 0
    q = np.clip(block / np.float32(E4M3[scale]), -6.0, 6.0)
    return [
        nearest_even(abs(Fraction(float(v))), E2M1) | (8 if np.signbit(v) else 0) for v in q
    ], scale


def bf16(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bfloat16)


def block(*values: float) -> torch.Tensor:
    """One block starting with values, the rest zero."""
    return bf16(values + (0.0,) * (KV_BLOCK - len(values)))


def nibbles(planes: NVFP4Planes) -> list[int]:
    return [n for byte in planes.codes.flatten().tolist() for n in (byte & 0xF, byte >> 4)]


def test_formats():
    assert KV_FORMATS == ("bf16", "nvfp4") == (BF16, NVFP4)
    assert KV_BLOCK == 16


@pytest.mark.parametrize("scale", [1.0, 0.875, 2.0**-6, 448.0])
@pytest.mark.parametrize(
    ("ulps", "expected"),
    [(-1, [0, 1, 2, 3, 4, 5, 6]), (0, [0, 2, 2, 4, 4, 6, 6]), (1, [1, 2, 3, 4, 5, 6, 7])],
)
def test_e2m1_ties_round_to_even_codes(scale, ulps, expected):
    """The midpoints between E2M1 values, and their BF16 neighbours, in a block whose peak of 6
    pins the scale."""
    ties = bf16([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]) * scale
    inputs = (ties.view(torch.int16) + ulps).view(torch.bfloat16)
    x = torch.cat((bf16([6.0 * scale]), inputs, -inputs, bf16([0.0])))
    planes = quantize_nvfp4_kv(x)
    assert planes.scales.float().item() == scale
    assert nibbles(planes) == [7, *expected, *(8 | c for c in expected), 0]
    values = [6.0, *(E2M1[c] for c in expected), *(-E2M1[c] for c in expected), 0.0]
    assert dequantize_nvfp4_kv(planes).tolist() == [v * scale for v in values]


def on_device(device: str, request) -> str:
    if device == "cuda":
        request.getfixturevalue("requires_cuda")
    return device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_codes_divide_once_at_an_e2m1_tie(device, request):
    """The contract is one IEEE division each for the scale and the code. With s = 0.46875,
    2.34375 / s is exactly 5, a tie that rounds to the even code 6 (4.0). A product with
    fp32(1 / s), as ModelOpt's kernels compute it, lands above the tie and picks code 7."""
    x = block(2.8125, 2.34375, -2.34375).to(on_device(device, request))
    planes = quantize_nvfp4_kv(x)
    assert planes.scales.float().item() == 0.46875
    assert nibbles(planes)[:3] == [7, 6, 8 | 6]
    assert dequantize_nvfp4_kv(planes).tolist()[:3] == [2.8125, 1.875, -1.875]
    assert torch.tensor(2.34375) * (1 / torch.tensor(0.46875)) > 5


def every_bf16_peak() -> torch.Tensor:
    """A block for every finite BF16 peak, with the BF16 values nearest each E2M1 midpoint of
    its unrounded scale, peak / 6."""
    peaks = torch.arange(0x7F80, dtype=torch.int16).view(torch.bfloat16)
    fractions = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]) / 6
    x = torch.zeros(len(peaks), KV_BLOCK)
    x[:, :8] = peaks.float()[:, None] * fractions
    x[:, 8:] = -x[:, :8]
    return x.bfloat16()


def assert_same_bytes(planes: NVFP4Planes, expected: NVFP4Planes):
    assert torch.equal(planes.codes.cpu(), expected.codes)
    assert torch.equal(planes.scales.cpu().view(torch.uint8), expected.scales.view(torch.uint8))


def test_cuda_matches_cpu_for_every_bf16_peak(requires_cuda):
    """CUDA stores the bytes the CPU does."""
    x = every_bf16_peak()
    cpu, cuda = quantize_nvfp4_kv(x), quantize_nvfp4_kv(x.to(current_device()))
    assert_same_bytes(cuda, cpu)
    assert torch.equal(
        dequantize_nvfp4_kv(cuda).cpu().view(torch.int16),
        dequantize_nvfp4_kv(cpu).view(torch.int16),
    )


def test_quantizer_replays_from_a_cuda_graph(requires_cuda):
    """A decode step quantizes the K and V it appends inside a captured graph, which admits no
    copy from the host. Each replay stores the bytes the CPU does for the rows then in place."""
    device = current_device()
    peaks = every_bf16_peak()
    x = torch.zeros_like(peaks, device=device)

    def step() -> tuple[NVFP4Planes, torch.Tensor]:
        planes = quantize_nvfp4_kv(x)
        return planes, dequantize_nvfp4_kv(planes)

    graph, (planes, values) = capture_graph(device, step, step)
    generator = torch.Generator().manual_seed(0)
    noise = (4 * torch.randn(peaks.shape, generator=generator)).bfloat16()
    for rows in (peaks, noise):
        x.copy_(rows)
        graph.replay()
        expected = quantize_nvfp4_kv(rows)
        assert_same_bytes(planes, expected)
        assert torch.equal(
            values.cpu().view(torch.int16), dequantize_nvfp4_kv(expected).view(torch.int16)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.float64])
def test_only_bf16_is_quantized(dtype):
    """The scale byte is proven for BF16 peaks; an fp32 peak could round another way."""
    with pytest.raises(ValueError, match="quantizes BF16 K or V"):
        quantize_nvfp4_kv(torch.zeros(KV_BLOCK, dtype=dtype))


def test_signed_zero():
    """A negative zero, and a negative that rounds to zero, keep their sign bit."""
    planes = quantize_nvfp4_kv(block(6.0, 0.0, -0.0, -0.125, 0.125))
    assert nibbles(planes)[:5] == [7, 0, 8, 8, 0]
    out = dequantize_nvfp4_kv(planes)
    assert out.tolist()[:5] == [6.0, 0.0, 0.0, 0.0, 0.0]
    assert out.signbit().tolist()[:5] == [False, False, True, True, False]


@pytest.mark.parametrize("peak", [0.0, -0.0, 2.0**-12, -6 * 2.0**-10])
def test_zero_scale_stores_positive_zero_codes(peak):
    """m / 6 at most 2^-10, half the smallest E4M3 value, rounds to the even zero."""
    planes = quantize_nvfp4_kv(block(peak, -peak, -(2.0**-20)))
    assert planes.scales.view(torch.uint8).item() == 0
    assert not planes.codes.any()
    out = dequantize_nvfp4_kv(planes)
    assert not out.any() and not out.signbit().any()


@pytest.mark.parametrize(
    ("peak", "byte", "codes"),
    [
        (6.5 * 2.0**-10, 1, [5, 8 | 3, 2]),  # x / s = 3.25, -1.625, 0.8125
        (6 * 2.0**-9, 1, [7, 8 | 5, 3]),  # 6, -3, 1.5
        (9 * 2.0**-9, 2, [6, 8 | 4, 2]),  # s = e4m3(1.5 * 2^-9), a tie, = 2^-8: 4.5, -2.25, 1.125
        (6 * 7 * 2.0**-9, 7, [7, 8 | 5, 3]),  # the largest subnormal
    ],
)
def test_subnormal_scales(peak, byte, codes):
    planes = quantize_nvfp4_kv(block(peak, -peak / 2, peak / 4))
    assert planes.scales.view(torch.uint8).item() == byte
    assert nibbles(planes)[:3] == codes
    assert dequantize_nvfp4_kv(planes).tolist()[:3] == [
        (-1 if c & 8 else 1) * E2M1[c & 7] * byte * 2.0**-9 for c in codes
    ]


@pytest.mark.parametrize("peak", [2688.0, 2704.0, 3e4, torch.inf])
def test_saturation(peak):
    """Past 448 * 6 the scale and then the codes saturate."""
    planes = quantize_nvfp4_kv(block(peak, -peak, 1344.0, -448.0))
    assert planes.scales.view(torch.uint8).item() == 0x7E
    assert nibbles(planes)[:4] == [7, 8 | 7, 5, 8 | 2]
    assert dequantize_nvfp4_kv(planes).tolist()[:4] == [2688.0, -2688.0, 1344.0, -448.0]


def test_even_channel_in_low_nibble():
    x = torch.cat((block(*(6.0, 0.5) * 8), block(*(-1.0, 6.0) * 8)))
    planes = quantize_nvfp4_kv(x)
    assert planes.codes.tolist() == [0x17] * 8 + [0x7A] * 8
    assert planes.scales.float().tolist() == [1.0, 1.0]
    torch.testing.assert_close(dequantize_nvfp4_kv(planes), x, rtol=0, atol=0)


def test_matches_exact_rounding():
    """Random blocks across the scale range, with ties, zeros and saturating peaks mixed in."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 40, 64, generator=generator)
    x *= (
        torch.exp2(torch.randint(-14, 13, (2, 3, 40, 4, 1), generator=generator))
        .expand(2, 3, 40, 4, KV_BLOCK)
        .reshape(x.shape)
    )
    x[torch.rand(x.shape, generator=generator) < 0.05] = 0.0
    # Round a quarter of the blocks onto an E2M1 half-step grid of their scale: ties.
    grid = x.unflatten(-1, (-1, KV_BLOCK))
    peak = grid.abs().amax(-1, keepdim=True)
    grid[:, :, ::4] = torch.round(grid[:, :, ::4] / peak[:, :, ::4] * 24) * peak[:, :, ::4] / 24
    x = x.bfloat16()
    planes = quantize_nvfp4_kv(x)
    assert planes.codes.shape == (2, 3, 40, 32) and planes.scales.shape == (2, 3, 40, 4)
    expected = [reference(b) for b in x.float().numpy().reshape(-1, KV_BLOCK)]
    assert planes.scales.view(torch.uint8).flatten().tolist() == [byte for _, byte in expected]
    assert nibbles(planes) == [code for codes, _ in expected for code in codes]
    assert {byte for _, byte in expected} >= {0, 1, 0x7E}  # zero, subnormal and saturated scales
    values = [
        float((-1 if code & 8 else 1) * E2M1[code & 7] * E4M3[byte])
        for codes, byte in expected
        for code in codes
    ]
    out = dequantize_nvfp4_kv(planes)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    assert out.double().flatten().tolist() == values  # the products are exact in BF16


def test_fake_quant_is_idempotent_for_normal_scales():
    """A normal scale is within 1/16 of m / 6, so the peak rounds to 6 and the block's next
    scale is 6 s / 6. A subnormal scale can be off by half: a peak that rounds to 3 halves it."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(4096, 32, generator=generator)
    x = (x * torch.exp2(torch.randint(0, 12, (4096, 1), generator=generator))).bfloat16()
    once = fake_quant_kv(x)
    original = quantize_nvfp4_kv(x)
    assert (original.scales.view(torch.uint8) >= 8).all()
    assert_same_bytes(quantize_nvfp4_kv(once), original)
    assert torch.equal(fake_quant_kv(once).view(torch.int16), once.view(torch.int16))

    subnormal = block(6.5 * 2.0**-10)  # s = 2^-9 and x / s = 3.25 rounds to 3: next m / 6 = 2^-10
    once = fake_quant_kv(subnormal)
    assert once[0].item() == 3 * 2.0**-9
    assert not fake_quant_kv(once).any()


def test_planes_validation():
    codes = torch.zeros(3, 5, 16, dtype=torch.uint8)
    scales = torch.zeros(3, 5, 2, dtype=torch.float8_e4m3fn)
    planes = NVFP4Planes(codes, scales)
    assert planes.head_dim == 32
    assert planes.nbytes == 3 * 5 * 18
    with pytest.raises(ValueError, match="uint8 codes"):
        NVFP4Planes(codes.int(), scales)
    with pytest.raises(ValueError, match="uint8 codes"):
        NVFP4Planes(codes, scales.view(torch.uint8))
    with pytest.raises(ValueError, match="16-channel block"):
        NVFP4Planes(codes[..., :12], scales)  # head_dim 24
    with pytest.raises(ValueError, match="16-channel block"):
        NVFP4Planes(codes[:2], scales)
    with pytest.raises(ValueError, match="unit stride"):
        NVFP4Planes(codes.repeat(1, 1, 2)[..., ::2], scales)
    with pytest.raises(ValueError, match="multiple of 16"):
        quantize_nvfp4_kv(torch.zeros(2, 24, dtype=torch.bfloat16))
    # Only the last axis needs a unit stride.
    assert NVFP4Planes(codes.transpose(0, 1), scales.transpose(0, 1)).nbytes == planes.nbytes


def test_empty_planes_are_zero_blocks():
    planes = NVFP4Planes.empty((2, 7, 3, 32), "cpu", axis=-3)
    assert planes.codes.shape == (2, 7, 3, 16) and planes.scales.shape == (2, 7, 3, 2)
    assert not planes.codes.any() and not planes.scales.view(torch.uint8).any()
    assert not dequantize_nvfp4_kv(planes).any()
    with pytest.raises(ValueError, match="multiple of 16"):
        NVFP4Planes.empty((2, 7, 3, 24), "cpu", axis=-3)


def test_bytes_per_token():
    """K and V together, per layer: Glimmer's 8 KV heads of 256 channels."""
    assert bytes_per_token(BF16, 8, 256) == 8192
    assert bytes_per_token(NVFP4, 8, 256) == 2304
    assert bytes_per_token(NVFP4, 1, 16) == 2 * (8 + 1)
    with pytest.raises(ValueError, match="multiple of 16"):
        bytes_per_token(NVFP4, 8, 40)
    with pytest.raises(ValueError, match="mxfp8"):
        bytes_per_token("mxfp8", 8, 256)


NKV, HEAD_DIM, MAX_LEN, WINDOW = 2, 32, 24, 8


def hybrid(sequences: int | None = None) -> LayeredKV:
    """Layers 0 and 3 in full-length BF16, 1, 2 and 4 in an NVFP4 ring of WINDOW rows."""
    batch = () if sequences is None else (sequences,)
    generator = torch.Generator().manual_seed(2)

    def values(layers: int, rows: int) -> torch.Tensor:
        return torch.randn(layers, *batch, rows, NKV, HEAD_DIM, generator=generator).bfloat16()

    full = KVGroup(BF16, MAX_LEN, values(2, MAX_LEN), values(2, MAX_LEN))
    ring = KVGroup(
        NVFP4,
        WINDOW,
        quantize_nvfp4_kv(values(3, WINDOW)),
        quantize_nvfp4_kv(values(3, WINDOW)),
    )
    return LayeredKV((full, ring), ((0, 0), (1, 0), (1, 1), (0, 1), (1, 2)))


def test_layered_kv_resolves_hybrid_layers():
    cache = hybrid()
    full, ring = cache.groups
    assert (full.layers, ring.layers) == (2, 3)
    fmt, k, v = cache.layer(3)
    assert fmt == BF16
    assert k.shape == (MAX_LEN, NKV, HEAD_DIM)
    assert k.data_ptr() == full.k[1].data_ptr() and v.data_ptr() == full.v[1].data_ptr()
    fmt, k, v = cache.layer(2)
    assert fmt == NVFP4
    assert k.codes.shape == (WINDOW, NKV, HEAD_DIM // 2)
    assert k.scales.shape == (WINDOW, NKV, HEAD_DIM // 16)
    assert k.codes.data_ptr() == ring.k.codes[1].data_ptr()
    assert v.scales.data_ptr() == ring.v.scales[1].data_ptr()
    torch.testing.assert_close(
        dequantize_nvfp4_kv(v), dequantize_nvfp4_kv(ring.v)[1], rtol=0, atol=0
    )


def test_layered_kv_counts_every_byte():
    cache = hybrid()
    full, ring = cache.groups
    assert full.nbytes == 2 * MAX_LEN * bytes_per_token(BF16, NKV, HEAD_DIM)
    assert ring.nbytes == 3 * WINDOW * bytes_per_token(NVFP4, NKV, HEAD_DIM)
    assert cache.nbytes == full.nbytes + ring.nbytes
    assert cache.nbytes == sum(t.nbytes for t in cache.session_views(MAX_LEN))


def test_session_views_follow_the_history():
    cache = hybrid()
    full, ring = cache.groups
    backing = [full.k, full.v, ring.k.codes, ring.k.scales, ring.v.codes, ring.v.scales]
    # A scheduler reserves rows ahead of a history, past the end of a full cache.
    spans = ((5, 5, 5), (MAX_LEN, MAX_LEN, WINDOW), (MAX_LEN + 64, MAX_LEN, WINDOW))
    for length, full_rows, ring_rows in spans:
        views = list(cache.session_views(length))
        assert [view.shape[1] for view in views] == [full_rows] * 2 + [ring_rows] * 4
        assert [view.data_ptr() for view in views] == [t.data_ptr() for t in backing]
        assert [view.shape[2:] for view in views] == [t.shape[2:] for t in backing]
    # Restoring a snapshot writes through the views.
    saved = [view.clone() for view in cache.session_views(5)]
    for view in cache.session_views(5):
        view.zero_()
    assert not full.k[:, :5].any() and full.k[:, 5:].any()
    for view, snapshot in zip(cache.session_views(5), saved, strict=True):
        view.copy_(snapshot)
    assert full.k[:, :5].any()


def test_slot_views_one_sequence():
    cache = hybrid(sequences=3)
    slot = cache.slot(1)
    assert slot.where == cache.where and slot.nbytes * 3 == cache.nbytes
    for index in range(5):
        fmt, k, v = cache.layer(index)
        slot_fmt, slot_k, slot_v = slot.layer(index)
        assert slot_fmt == fmt
        if fmt == NVFP4:
            k, v, slot_k, slot_v = k.codes, v.scales, slot_k.codes, slot_v.scales
        assert slot_k.data_ptr() == k[1].data_ptr() and slot_k.shape == k[1].shape
        assert slot_v.data_ptr() == v[1].data_ptr() and slot_v.shape == v[1].shape
    assert [view.shape[1] for view in slot.session_views(MAX_LEN)] == [MAX_LEN] * 2 + [WINDOW] * 4
    pair = cache.slot(slice(0, 2))
    assert pair.groups[0].k.shape[:2] == (2, 2) and pair.nbytes * 3 == cache.nbytes * 2


def test_single_bf16_group_keeps_k_and_v():
    """A draft or assistant cache stays readable as two tensors."""
    k = torch.zeros(4, MAX_LEN, NKV, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.ones_like(k)
    cache = LayeredKV((KVGroup(BF16, MAX_LEN, k, v),), tuple((0, i) for i in range(4)))
    assert cache.k is k and cache.v is v
    batch = LayeredKV(
        (KVGroup(BF16, MAX_LEN, k.unflatten(0, (2, 2)), v.unflatten(0, (2, 2))),),
        ((0, 0), (0, 1)),
    )
    assert batch.slot(1).k.data_ptr() == k[1].data_ptr()
    assert batch.slot(1).v.shape == (2, MAX_LEN, NKV, HEAD_DIM)
    planes = quantize_nvfp4_kv(k)
    quantized = LayeredKV((KVGroup(NVFP4, MAX_LEN, planes, planes),), cache.where)
    for other in (hybrid(), quantized):
        for name in ("k", "v"):
            with pytest.raises(ValueError, match="one bf16 group"):
                getattr(other, name)


def test_position_axis_follows_the_family_layout():
    """[layer, KV head, position, channel], as Qwen4 and Inkling store it."""
    k = torch.zeros(2, NKV, MAX_LEN, HEAD_DIM, dtype=torch.bfloat16)
    cache = LayeredKV((KVGroup(BF16, MAX_LEN, k, k.clone()),), ((0, 0), (0, 1)), axis=-2)
    assert [view.shape for view in cache.session_views(5)] == [(2, NKV, 5, HEAD_DIM)] * 2
    with pytest.raises(ValueError, match="24 rows"):
        LayeredKV(cache.groups, cache.where)
    with pytest.raises(ValueError, match="precede the channels"):
        LayeredKV(cache.groups, cache.where, axis=2)


def test_group_validation():
    k = torch.zeros(2, MAX_LEN, NKV, HEAD_DIM, dtype=torch.bfloat16)
    planes = quantize_nvfp4_kv(k)
    with pytest.raises(ValueError, match="mxfp8"):
        KVGroup("mxfp8", MAX_LEN, k, k)
    with pytest.raises(ValueError, match="cannot hold NVFP4Planes"):
        KVGroup(BF16, MAX_LEN, k, planes)
    with pytest.raises(ValueError, match="cannot hold Tensor"):
        KVGroup(NVFP4, MAX_LEN, k, planes)
    with pytest.raises(ValueError, match="cannot hold torch.float32"):
        KVGroup(BF16, MAX_LEN, k.float(), k.float())
    with pytest.raises(ValueError, match="differ in shape"):
        KVGroup(BF16, MAX_LEN, k, k[:1])
    group = KVGroup(BF16, MAX_LEN, k, k.clone())
    with pytest.raises(ValueError, match="at least one group"):
        LayeredKV((), ())
    for where in (((0, 0),), ((0, 0), (0, 0)), ((0, 0), (0, 2)), ((0, 0), (1, 0))):
        with pytest.raises(ValueError, match="exactly once"):
            LayeredKV((group,), where)
    with pytest.raises(ValueError, match="16 rows"):
        LayeredKV((KVGroup(BF16, 16, k, k.clone()),), ((0, 0), (0, 1)))
