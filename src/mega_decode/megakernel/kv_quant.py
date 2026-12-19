"""NVFP4 K/V cache rows on the device: quantize a head's bf16 channels as they are appended and
decode them back to their exact bf16 values for attention.

A cached row stores each 16-channel block (along the head dimension) as 8 code bytes (E2M1,
channel 2j in byte j's low nibble, 2j + 1 in its high nibble, as ``quant_gemv.nvfp4_bf16x8``
decodes them) and one E4M3 scale byte, with a unit global scale. Per block ``x``:

- ``m = max |x|`` (``max.f32``, NaNs dropped) and ``s = e4m3(m / 6)`` (``div.rn.f32``, then
  ``cvt.rn.satfinite``: to nearest even, at most 448);
- ``s == 0`` (``m / 6 <= 2^-10``) stores 16 ``+0`` codes, otherwise each code is
  ``e2m1(x / s)`` (``div.rn.f32``, ``cvt.rn.satfinite``: to nearest even, saturating at +-6,
  the sign kept on zero);
- the decoded value is ``e2m1 * s``, exact in bf16 (``cvt`` and ``mul.rn.bf16x2``).

Each rounding is one explicit ``.rn`` instruction (``act_quant.f32_op``) that ptxas cannot
contract, so the codes are reproducible from the bf16 inputs alone. A block holding a NaN is
outside this contract.

``nvfp4_kv_block`` quantizes a block spread over 1, 4 or 16 lanes, which covers a head's
append layouts: a lane's 4 consecutive channels (``lanes=4``) or channel ``l + 32 i`` of lane
``l`` (``lanes=16``, one call per ``i``). Register attention decodes 8 or 16 channels a lane
(``nvfp4_kv_frag8``, ``nvfp4_kv_words16``) in place of ``regmath.load_words16``; split-KV
attention stages decoded rows into ``flash_tile`` tiles (``fetch_nvfp4_rows``,
``store_dequant_rows``).
"""

import operator

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, cute

from .act_quant import block_max, f32_op, halves, round_pair
from .constants import HEAD_DIM
from .flash_tile import tile_chunk
from .quant_gemv import e4m3_scale, nvfp4_bf16x8
from .regmath import group_reduce

E2M1_MAX = 6.0


def nvfp4_kv_block(x, lanes: int = 1) -> tuple:
    """``(code words, scale byte)`` of a 16-channel block of fp32 values (bf16 K or V): ``x``
    holds the lane's ``16 / lanes`` consecutive channels, the block's ``lanes`` (1, 4 or 16)
    neighbouring lanes of an aligned group in channel order; every lane of the warp must call
    it when ``lanes > 1``. Every lane of the block gets its 8 code bytes as two words (byte j
    at byte ``j % 4`` of word ``j // 4``) and its E4M3 scale byte."""
    n = 16 // lanes
    m = block_max(x, n, lanes)
    scale_word, scale_codes = round_pair("e4m3", f32_op("div.rn", m, Float32(E2M1_MAX)), 0.0)
    scale, _ = halves(scale_word)
    empty = scale == 0.0
    divisor = cutlass.select_(empty, Float32(1.0), scale)  # no division by zero
    codes = []
    for j in range(0, n, 2):
        hi = f32_op("div.rn", x[j + 1], divisor) if n > 1 else Float32(0.0)
        codes.append(round_pair("e2m1", f32_op("div.rn", x[j], divisor), hi)[1])
    if n == 1:
        codes[0] = codes[0] & 0xF
    words = [Int32(0)] * -(-len(codes) // 4)
    for j, code in enumerate(codes):
        words[j // 4] = words[j // 4] | (code << (8 * (j % 4)))
    words = [cutlass.select_(empty, Int32(0), w) for w in words]
    byte = scale_codes & 0xFF
    if lanes == 1:
        return words, byte
    # The lane's 4n code bits go to bit 4n p of the block's 64, for its position p in the
    # block: OR them over the lanes sharing a word, then swap words with the other half.
    per_word = 32 // (4 * n)
    p = cute.arch.lane_idx() % lanes
    word = group_reduce(operator.or_, words[0] << (4 * n * (p % per_word)), per_word)
    other = cute.arch.shuffle_sync_bfly(word, offset=per_word)
    first = p < per_word
    return [cutlass.select_(first, word, other), cutlass.select_(first, other, word)], byte


def nvfp4_kv_values(words: list, byte) -> list:
    """The bf16x2 words of the exact values of NVFP4 code words (8 channels each) with E4M3
    scale byte ``byte``, 4 per code word (channels 2j, 2j + 1 in word j, the even one low)."""
    scale = e4m3_scale(byte)
    return [value for word in words for value in nvfp4_bf16x8(word, scale)]


@cute.jit
def _byte_words(row, tile, n: cutlass.Constexpr):
    # Bytes 4 n tile .. 4 n tile + 4 n - 1 of a byte row as n words, in one aligned load.
    vec = cute.local_tile(row, (4 * n,), (tile,))
    frag = cute.make_rmem_tensor((4 * n,), Uint8)
    cute.autovec_copy(cute.make_tensor(vec.iterator.align(4 * n), vec.layout), frag)
    return cute.recast_tensor(frag, Int32)


@cute.jit
def code_words(codes_row, ch, n: cutlass.Constexpr):
    """The ``n`` (1 or 2) code words of channels ``ch .. ch + 8 n - 1`` (``ch`` a multiple
    of ``8 n``) in one load. Rows of whole 8-byte blocks in an aligned cache start at
    multiples of 8 bytes, so the load is aligned however the caller sliced the row."""
    return _byte_words(codes_row, ch // (8 * n), n)


@cute.jit
def head_scales(scales_row, ch):
    """The 8 scale bytes of the head from channel ``ch`` (a multiple of ``HEAD_DIM``) as two
    words in one load, block b at byte b % 4 of word b // 4 (``scale_byte``). Rows of whole
    heads start at multiples of 8 bytes, so the load is aligned."""
    return _byte_words(scales_row, ch // HEAD_DIM, 2)


def scale_byte(word, index) -> Int32:
    """Byte ``index`` (0 .. 3) of a ``head_scales`` word."""
    return (word >> (8 * index)) & 0xFF


def scale_of(scales_row, ch) -> Int32:
    """The scale byte of channel ``ch``. CuTeDSL's ``Int32`` of a ``Uint8`` can sign-extend
    (``arith.extsi``, from the signedness of the result), so mask it."""
    return Int32(scales_row[ch // 16]) & 0xFF


@cute.jit
def nvfp4_kv_frag8(codes_row, scales_row, ch):
    """``regmath.load_words16`` of an NVFP4 row: the 4 bf16x2 words of channels ``ch .. ch +
    7`` (``ch`` a multiple of 8) from the row's code bytes (``codes_row``, Uint8) and scale
    bytes (``scales_row``, Uint8)."""
    return nvfp4_kv_values([code_words(codes_row, ch, 1)[0]], scale_of(scales_row, ch))


@cute.jit
def nvfp4_kv_words16(codes_row, scales_row, ch):
    """The 8 bf16x2 words of a whole block, channels ``ch .. ch + 15`` (``ch`` a multiple of
    16): one 8-byte code load and one scale byte."""
    words = code_words(codes_row, ch, 2)
    return nvfp4_kv_values([words[0], words[1]], scale_of(scales_row, ch))


@cute.jit
def store_nvfp4_block(codes_row, scales_row, ch, words, byte):
    """Store a block's ``nvfp4_kv_block`` code words and scale byte as channels ``ch .. ch + 15``
    (``ch`` a multiple of 16) of a row, the codes in one aligned 8-byte store."""
    frag = cute.make_rmem_tensor((2,), Int32)
    frag[0], frag[1] = words[0], words[1]
    vec = cute.local_tile(codes_row, (8,), (ch // 16,))
    cute.autovec_copy(
        cute.recast_tensor(frag, Uint8), cute.make_tensor(vec.iterator.align(8), vec.layout)
    )
    scales_row[ch // 16] = Uint8(byte)


@cute.jit
def prefetch_nvfp4_row(codes_row, scales_row, ch, level: cutlass.Constexpr = "L2"):
    """Prefetch into ``level`` the lines holding a row's codes and scale byte of channel ``ch``.
    In a cache whose rows start at multiples of 64 bytes, a 128-channel head's 64 code bytes and 8
    scale bytes each sit in one 128-byte line."""
    cute.arch.prefetch((codes_row.iterator + ch // 2).llvm_ptr, cache_level=level)
    cute.arch.prefetch((scales_row.iterator + ch // 16).llvm_ptr, cache_level=level)


@cute.jit
def fetch_nvfp4_rows(codes, scales, first, end, frag, tid, threads: cutlass.Constexpr):
    """``flash_tile.fetch_rows`` of one head's NVFP4 rows: ``codes`` (row, HEAD_DIM // 2) and
    ``scales`` (row, HEAD_DIM // 16) bytes into ``frag``, (copies, 2) Int32 registers
    holding each 8-channel chunk's code word and scale byte until ``store_dequant_rows``
    decodes them. Rows from ``end`` on replicate the last valid row."""
    for i in cutlass.range_constexpr(frag.shape[0]):
        row, col = tile_chunk(i, tid, threads)
        r = cutlass.min(first + row, end - 1)
        frag[i, 0] = code_words(codes[r, None], 8 * col, 1)[0]
        frag[i, 1] = scale_of(scales[r, None], 8 * col)


@cute.jit
def store_dequant_rows(frag, dst, tid, threads: cutlass.Constexpr):
    """Decode a thread's ``fetch_nvfp4_rows`` registers into the bf16 tile ``dst``
    (``flash_tile.tile_layout``), swizzled as ``flash_tile.store_rows``."""
    for i in cutlass.range_constexpr(frag.shape[0]):
        row, col = tile_chunk(i, tid, threads)
        values = nvfp4_kv_values([frag[i, 0]], frag[i, 1])
        words = cute.make_rmem_tensor((4,), Int32)
        for j in cutlass.range_constexpr(4):
            words[j] = values[j]
        cute.autovec_copy(cute.recast_tensor(words, BFloat16), dst[None, col ^ (row & 7), row])
