"""The NVFP4 K/V cache helpers (``megakernel.kv_quant``) against a PyTorch oracle written from
the format's definition, bit for bit: the quantizer over 1, 4 and 16 lanes, the 8- and
16-channel register decodes and the split-KV tile staging; and each probe's offline PTX for
SM100 and GB10."""

import re

import cutlass
import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.compat import SmemAllocator
from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Uint8, cute

from mega_decode.megakernel.constants import HEAD_DIM
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.flash_tile import tile_layout
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv, quantize_nvfp4_kv
from mega_decode.megakernel.kv_quant import (
    fetch_nvfp4_rows,
    nvfp4_kv_block,
    nvfp4_kv_frag8,
    nvfp4_kv_words16,
    prefetch_nvfp4_row,
    store_dequant_rows,
    store_nvfp4_block,
)

THREADS = 128
TILE_ROWS = 32  # split-KV tile: 4 fetches a thread
HEADS = 2


# ------------------------------------------------------------------ oracle


def e4m3_magnitudes() -> torch.Tensor:
    """Values of the E4M3 codes 0 .. 0x7E (0x7F is NaN), ascending."""
    code = torch.arange(0x7F, dtype=torch.float64)
    exponent, mantissa = code // 8, code % 8
    normal = (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    return torch.where(exponent == 0, mantissa * 2.0**-9, normal)


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)
E4M3 = e4m3_magnitudes()


def round_to_code(v: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Codes (indices into the ascending ``table``) of the nonnegative float64 values ``v``
    rounded to nearest, ties to the even code, saturating at the largest."""
    v = v.clamp(max=table[-1].item())
    hi = torch.searchsorted(table, v)
    lo = (hi - 1).clamp(min=0)
    mid = (table[lo] + table[hi]) / 2  # exact: dyadic values well inside float64
    tie = torch.where(lo % 2 == 0, lo, hi)
    return torch.where(v < mid, lo, torch.where(v > mid, hi, tie))


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(codes, scales)`` bytes of bf16 rows ``x`` ``(..., C)``: per 16-channel block,
    ``s = e4m3(m / 6)`` for ``m = max |x|`` and codes ``e2m1(x / s)`` (all ``+0`` when ``s`` is
    0), each division an fp32 IEEE one, packed two a byte, the even channel low."""
    xf = x.float().cpu().reshape(-1, 16)
    m = xf.abs().amax(1, keepdim=True)
    scale_code = round_to_code((m / torch.full_like(m, 6.0)).double(), E4M3)
    scale = E4M3[scale_code].float()
    q = xf / torch.where(scale == 0, 1.0, scale).expand_as(xf)  # (codes of s = 0 are 0)
    code = round_to_code(q.abs().double(), E2M1) | (q.signbit().long() << 3)
    code = torch.where(scale == 0, 0, code)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    shape = x.shape[:-1]
    return (
        packed.to(torch.uint8).reshape(*shape, -1).to(x.device),
        scale_code.to(torch.uint8).reshape(*shape, -1).to(x.device),
    )


def dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """bf16 values ``e2m1 * s`` of code bytes ``(..., C / 2)`` and non-NaN scale bytes
    ``(..., C / 16)``."""
    codes, scales = codes.cpu().long(), scales.cpu().long()
    nibble = torch.stack([codes & 0xF, codes >> 4], -1).flatten(-2)
    value = E2M1[nibble & 7] * torch.where(nibble >= 8, -1.0, 1.0)
    scale = E4M3[scales & 0x7F] * torch.where(scales >= 0x80, -1.0, 1.0)
    return (value * scale.repeat_interleave(16, -1)).bfloat16()


def blocks() -> torch.Tensor:
    """bf16 16-channel blocks: real-range K (RMS-normalized, outlier channels) and V rows, 80
    decades of magnitude, then edge blocks: signed zeros, scales that underflow (with a tie at
    ``m / 6 = 2^-10``), subnormal scales, E4M3 scale ties, saturation past 6 * 448, every E2M1
    tie and code, and infinities."""
    gen = torch.Generator().manual_seed(0)
    k = torch.randn(64, HEAD_DIM, generator=gen)
    k[:, torch.randint(HEAD_DIM, (6,), generator=gen)] *= 20
    k = k * torch.rsqrt(k.square().mean(1, keepdim=True))
    v = torch.randn(64, HEAD_DIM, generator=gen) * 0.05
    v[:, torch.randint(HEAD_DIM, (4,), generator=gen)] *= 30
    decades = torch.randn(81, 16, generator=gen) * torch.logspace(-40, 38, 81)[:, None]
    choices = torch.cat([torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]), E2M1.float()])
    ties = choices[torch.randint(len(choices), (32, 16), generator=gen)]
    ties = ties * (torch.randint(2, (32, 16), generator=gen) * 2 - 1)
    ties[:16, 0] = 6.0  # s = 1: x / s is x
    ties[16:] *= 0.5
    ties[16:, 0] = 3.0  # s = 0.5
    edge = torch.randn(14, 16, generator=gen)
    edge[0] = 0.0
    edge[1] = -0.0
    edge[2, ::2] = -0.0
    edge[2, 1::2] = 2.0**-133  # bf16 subnormal: s underflows to 0
    edge[3] = edge[3].clamp(-1, 1) * 6 * 2.0**-10  # m / 6 <= 2^-10: s = 0
    edge[3, 0] = -6 * 2.0**-10  # the tie rounds to s = 0 (the even code)
    edge[4] *= 0.001  # subnormal scales
    edge[5] *= 0.01
    edge[6] = edge[6].clamp(-1, 1) * 6.375
    edge[6, 3] = 6.375  # m / 6 = 1.0625: the tie of 1.0 and 1.125 rounds to 1.0
    edge[7] = edge[7].clamp(-1, 1) * 7.125
    edge[7, 9] = -7.125  # m / 6 = 1.1875 rounds to 1.25
    edge[8] *= 3000  # s = 448; codes saturate at +-6
    edge[9, 4] = 1e4
    edge[10] = edge[10].sign() * 3.3895e38
    edge[11, 0] = -(2.0**-10)  # small values next to a scale of 2^-9: codes of -0 and +-0.5
    edge[11, 1:] = torch.linspace(-(2.0**-10), 2.0**-10, 15)
    edge[11, 2] = 6 * 2.0**-9
    edge[12, 5] = float("inf")
    edge[13, :8] = -float("inf")
    rows = [k.reshape(-1, 16), v.reshape(-1, 16), decades, ties, edge]
    return torch.cat(rows).bfloat16()


def test_oracle_rounds_by_definition():
    """The oracle's rounding on hand-checked values: ties to even, saturation, signed zero."""
    v = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, 1e30, 0.2], dtype=torch.float64)
    assert E2M1[round_to_code(v, E2M1)].tolist() == [0, 1, 1, 2, 2, 4, 4, 6, 6, 0]
    assert E4M3[-1] == 448 and E4M3[1] == 2.0**-9 and E4M3[8] == 2.0**-6
    scale = E4M3[round_to_code(torch.tensor([2.0**-10, 1.0625, 1.1875, 500.0]).double(), E4M3)]
    assert scale.tolist() == [0.0, 1.0, 1.25, 448.0]
    x = torch.tensor([[-0.0, 6.0, -3.0, 5.0, 2.0**-5, 100.0] + [0.0] * 10]).bfloat16()
    codes, scales = quantize(x)
    assert scales.item() == 0x58  # 100 / 6 rounds to 16
    # x / 16: -0, 0.375, -0.1875, 0.3125, 2^-9, 6.25 round to -0, 0.5, -0, 0.5, 0, 6
    assert codes[0, :3].tolist() == [0x18, 0x18, 0x70]
    assert dequantize(codes, scales)[0, :6].tolist() == [-0.0, 8.0, -0.0, 8.0, 0.0, 96.0]


def every_scale_and_code() -> tuple[torch.Tensor, torch.Tensor]:
    """Code and scale bytes, ``HEADS`` heads a row, decoding every finite scale byte (signed
    zeros and subnormals too) with each of the 16 codes."""
    finite = torch.tensor([b for b in range(256) if b & 0x7F != 0x7F], dtype=torch.uint8)
    blocks_per_row = HEADS * HEAD_DIM // 16
    scales = torch.cat([finite, finite[: -len(finite) % blocks_per_row]])
    nibbles = torch.arange(16, dtype=torch.uint8)
    block = nibbles[0::2] | (nibbles[1::2] << 4)
    codes = block.repeat(len(scales)).view(-1, HEADS * HEAD_DIM // 2)
    return codes, scales.view(-1, blocks_per_row)


def test_host_quantizer_matches_the_oracle():
    """``kv_cache.quantize_nvfp4_kv``, which the oracle model and the tests' expected caches
    use, writes the oracle's bytes for every edge block."""
    x = blocks()
    planes = quantize_nvfp4_kv(x)
    codes, scales = quantize(x)
    assert torch.equal(planes.codes, codes)
    assert torch.equal(planes.scales.view(torch.uint8), scales)


def test_host_decode_matches_the_oracle():
    """``kv_cache.dequantize_nvfp4_kv`` decodes every finite scale with every code."""
    codes, scales = every_scale_and_code()
    planes = NVFP4Planes(codes, scales.view(torch.float8_e4m3fn))
    expected = dequantize(codes, scales)
    assert torch.equal(dequantize_nvfp4_kv(planes).view(torch.int16), expected.view(torch.int16))


# ------------------------------------------------------------------ probes


@cute.kernel
def block_kernel(lanes: cutlass.Constexpr, x: cute.Tensor, codes: cute.Tensor,
                 scales: cute.Tensor):  # fmt: skip
    """Thread t holds channels ``n p .. n p + n - 1`` (``n = 16 / lanes``, ``p = t % lanes``)
    of block ``t // lanes`` and writes what ``nvfp4_kv_block`` returned to it: as words, or
    with ``store_nvfp4_block`` into the byte planes of whole rows."""
    n = 16 // lanes
    total = x.shape[0] * lanes
    t = cute.arch.block_idx()[0] * THREADS + cute.arch.thread_idx()[0]
    first = cutlass.min(t, total - 1) // lanes * 16 + t % lanes * n
    v = cute.make_rmem_tensor((n,), Float32)
    for k in cutlass.range_constexpr(n):
        v[k] = Float32(x[(first + k) // 16, (first + k) % 16])
    words, byte = nvfp4_kv_block(v, lanes)
    if t < total:
        if cutlass.const_expr(scales.element_type == Uint8):
            r, b = t // scales.shape[1], t % scales.shape[1]
            store_nvfp4_block(codes[r, None], scales[r, None], 16 * b, words, byte)
        else:
            for j in cutlass.range_constexpr(2):
                codes[t, j] = words[j]
            scales[t] = byte


@cute.jit
def run_block(lanes: cutlass.Constexpr, x: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor,
              stream: cuda.CUstream):  # fmt: skip
    grid = (-(-cute.size(scales) // THREADS), 1, 1)
    block_kernel(lanes, x, codes, scales).launch(grid=grid, block=(THREADS, 1, 1), stream=stream)


@cute.kernel
def decode_kernel(width: cutlass.Constexpr, codes: cute.Tensor, scales: cute.Tensor,
                  out: cute.Tensor):  # fmt: skip
    """Thread t decodes the t-th ``width``-channel slice of the rows into bf16x2 words."""
    per_row = codes.shape[1] * 2 // width
    t = cute.arch.block_idx()[0] * THREADS + cute.arch.thread_idx()[0]
    if t < codes.shape[0] * per_row:
        r, ch = t // per_row, t % per_row * width
        if cutlass.const_expr(width == 8):
            words = nvfp4_kv_frag8(codes[r, None], scales[r, None], ch)
        else:
            words = nvfp4_kv_words16(codes[r, None], scales[r, None], ch)
        for j in cutlass.range_constexpr(width // 2):
            out[r, ch // 2 + j] = words[j]


@cute.jit
def run_decode(width: cutlass.Constexpr, codes: cute.Tensor, scales: cute.Tensor,
               out: cute.Tensor, stream: cuda.CUstream):  # fmt: skip
    grid = (-(-cute.size(out) * 2 // width // THREADS), 1, 1)
    decode_kernel(width, codes, scales, out).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream
    )


@cute.kernel
def tile_kernel(rows: cutlass.Constexpr, codes: cute.Tensor, scales: cute.Tensor,
                out: cute.Tensor, first: Int32, end: Int32):  # fmt: skip
    """CTA h stages rows ``first ..`` of head h through registers into a shared tile, then
    copies the tile out unswizzled to ``out[h]`` ``(rows, HEAD_DIM)``."""
    head, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    code_bytes, scale_bytes = HEAD_DIM // 2, HEAD_DIM // 16
    kc = cute.make_tensor(
        codes.iterator + head * code_bytes,
        cute.make_layout((codes.shape[0], code_bytes), stride=(codes.layout.stride[0], 1)),
    )
    sc = cute.make_tensor(
        scales.iterator + head * scale_bytes,
        cute.make_layout((scales.shape[0], scale_bytes), stride=(scales.layout.stride[0], 1)),
    )
    smem = SmemAllocator()
    tile = smem.allocate_tensor(BFloat16, tile_layout(rows), 16)
    frag = cute.make_rmem_tensor((rows * HEAD_DIM // 8 // THREADS, 2), Int32)
    prefetch_nvfp4_row(kc[end - 1, None], sc[end - 1, None], 0)
    fetch_nvfp4_rows(kc, sc, first, end, frag, tid, THREADS)
    store_dequant_rows(frag, tile, tid, THREADS)
    cute.arch.barrier()
    for i in cutlass.range_constexpr(rows * HEAD_DIM // THREADS):
        k = i * THREADS + tid
        r, c = k // HEAD_DIM, k % HEAD_DIM
        out[head, r, c] = tile[c % 8, (c // 8) ^ (r % 8), r]


@cute.jit
def run_tile(rows: cutlass.Constexpr, codes: cute.Tensor, scales: cute.Tensor, out: cute.Tensor,
             first: Int32, end: Int32, stream: cuda.CUstream):  # fmt: skip
    tile_kernel(rows, codes, scales, out, first, end).launch(
        grid=(out.shape[0], 1, 1), block=(THREADS, 1, 1), stream=stream
    )


CUTE_DTYPES = {torch.bfloat16: BFloat16, torch.int32: Int32, torch.uint8: Uint8}


# The test package's source fingerprint excludes the probes' mega_decode imports.
@jit_cache(persistent=False)
def compile_probe(entry, static: int, operands: tuple, scalars: int, gpu_arch: str):
    """``entry`` (``run_block``, ``run_decode``, ``run_tile``) for the constexpr ``static``
    over compact operands of these ``(dtype, shape)``s and ``scalars`` Int32 arguments."""
    fakes = [make_fake_compact_tensor(CUTE_DTYPES[dtype], shape) for dtype, shape in operands]
    return compile_tvm_ffi(entry, static, *fakes, *[Int32(0)] * scalars,
                           name=f"kv_quant_{entry.__name__}_{static}",
                           gpu_arch=gpu_arch)  # fmt: skip


def run(entry, static: int, tensors: tuple, scalars: tuple = ()) -> None:
    operands = tuple((t.dtype, tuple(t.shape)) for t in tensors)
    gpu_arch = hardware(tensors[0].device).gpu_arch
    compile_probe(entry, static, operands, len(scalars), gpu_arch)(*tensors, *scalars)


def random_rows(rows: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random code bytes and every non-NaN scale byte (negative ones too), ``HEADS`` heads a
    row."""
    codes = torch.randint(256, (rows, HEADS * HEAD_DIM // 2), generator=gen, dtype=torch.uint8)
    finite = torch.tensor([b for b in range(256) if b & 0x7F != 0x7F], dtype=torch.uint8)
    scales = finite[torch.arange(rows * HEADS * HEAD_DIM // 16) % len(finite)]
    scales = scales[torch.randperm(scales.numel(), generator=gen)].view(rows, -1)
    return codes.cuda(), scales.cuda()


# ------------------------------------------------------------------ device tests


@pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")
@pytest.mark.parametrize("lanes", [1, 4, 16])
def test_block_matches_the_oracle(lanes):
    """Every lane of a block gets the oracle's 8 code bytes and scale byte."""
    x = blocks().cuda()
    x = torch.cat([x, x.new_zeros(-x.shape[0] % 32, 16)])  # whole warps for the shuffles
    count = x.shape[0] * lanes
    codes = torch.full((count, 2), -1, device="cuda", dtype=torch.int32)
    scales = torch.full((count,), -1, device="cuda", dtype=torch.int32)
    run(run_block, lanes, (x, codes, scales))
    expected_codes, expected_scales = quantize(x)
    expected_codes = expected_codes.view(torch.int32).repeat_interleave(lanes, 0)
    assert torch.equal(codes, expected_codes)
    assert torch.equal(scales, expected_scales.int().view(-1).repeat_interleave(lanes))


@pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")
@pytest.mark.parametrize("width", [8, 16])
def test_register_decode_matches_the_oracle(width):
    """``nvfp4_kv_frag8`` and ``nvfp4_kv_words16`` decode every code and scale byte to the
    oracle's bf16 values, signed zeros included: random rows, then every finite scale with
    every code."""
    codes, scales = random_rows(48, torch.Generator().manual_seed(width))
    codes, scales = (
        torch.cat([a, b.cuda()]) for a, b in zip((codes, scales), every_scale_and_code())
    )
    out = torch.full((codes.shape[0], HEADS * HEAD_DIM // 2), -1, device="cuda", dtype=torch.int32)
    run(run_decode, width, (codes, scales, out))
    expected = dequantize(codes, scales).view(torch.int16).cuda()
    torch.testing.assert_close(out.view(torch.int16), expected, rtol=0, atol=0)


@pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")
@pytest.mark.parametrize("first, end", [(0, 40), (5, 17), (37, 40)])
def test_tile_staging_matches_the_oracle(first, end):
    """``fetch_nvfp4_rows`` then ``store_dequant_rows`` stage each head's decoded rows ``first
    ..`` swizzled as ``flash_tile`` reads them, rows from ``end`` replicating row ``end - 1``."""
    codes, scales = random_rows(40, torch.Generator().manual_seed(end))
    out = torch.full((HEADS, TILE_ROWS, HEAD_DIM), torch.nan, device="cuda", dtype=torch.bfloat16)
    run(run_tile, TILE_ROWS, (codes, scales, out), (first, end))
    rows = (first + torch.arange(TILE_ROWS)).clamp(max=end - 1)
    expected = dequantize(codes, scales)[rows].view(TILE_ROWS, HEADS, HEAD_DIM).transpose(0, 1)
    torch.testing.assert_close(
        out.view(torch.int16), expected.contiguous().view(torch.int16).cuda(), rtol=0, atol=0
    )


@pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")
def test_quantized_round_trip_on_the_device():
    """``store_nvfp4_block`` stores the device quantizer's blocks as the oracle's bytes, which
    decode on the device to the oracle's values."""
    x = blocks().cuda()
    x = torch.cat([x, x.new_zeros(-x.shape[0] % (HEADS * HEAD_DIM // 16), 16)])  # whole rows
    rows = x.numel() // (HEADS * HEAD_DIM)
    codes = x.new_empty((rows, HEADS * HEAD_DIM // 2), dtype=torch.uint8)
    scales = x.new_empty((rows, HEADS * HEAD_DIM // 16), dtype=torch.uint8)
    run(run_block, 1, (x, codes, scales))
    want_codes, want_scales = quantize(x.view(rows, -1))
    assert torch.equal(codes, want_codes)
    assert torch.equal(scales, want_scales)
    out = torch.empty(rows, HEADS * HEAD_DIM // 2, device="cuda", dtype=torch.int32)
    run(run_decode, 16, (codes, scales, out))
    expected = dequantize(want_codes, want_scales)
    torch.testing.assert_close(
        out.view(torch.bfloat16).cpu().view(torch.int16),
        expected.view(torch.int16),
        rtol=0,
        atol=0,
    )


# ------------------------------------------------------------------ offline PTX

PROBES = [
    (run_block, lanes, ((torch.bfloat16, (32, 16)), (torch.int32, (32 * lanes, 2)),
                        (torch.int32, (32 * lanes,))), 0, "cvt.rn.satfinite.e2m1x2.f32")
    for lanes in (1, 4, 16)
] + [
    (run_decode, width, ((torch.uint8, (4, 64)), (torch.uint8, (4, 8)), (torch.int32, (4, 64))),
     0, "cvt.rn.bf16x2.e2m1x2")
    for width in (8, 16)
] + [
    (run_tile, TILE_ROWS, ((torch.uint8, (40, 128)), (torch.uint8, (40, 16)),
                           (torch.bfloat16, (HEADS, TILE_ROWS, HEAD_DIM))), 2, "prefetch.global.L2")
]  # fmt: skip


@pytest.mark.parametrize("arch", ["sm_100a", "sm_121a"])
@pytest.mark.parametrize("entry, static, operands, scalars, instruction", PROBES)
def test_probes_compile_offline(tmp_path, arch, entry, static, operands, scalars, instruction):
    """Each probe compiles for SM100 and GB10 without a GPU of that architecture."""
    with capture_ptx(tmp_path) as out:
        compile_probe.__wrapped__(entry, static, operands, scalars, arch)
    (ptx,) = out.glob("*.ptx")
    text = read_ptx(ptx)
    assert re.search(r"^\.target\s+(\S+)", text, re.MULTILINE)[1] == arch
    assert instruction in text
