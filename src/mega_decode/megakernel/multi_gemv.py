"""BF16 multi-token GEMVs: multiply a 32-row weight tile by up to eight input rows using
``mma.sync.m16n8k16`` with fp32 accumulators. The tokens are the MMA's N = 8 columns.

Weights arrive through four 32 x 64 bf16 boxes per stage with 128-byte swizzling
(``ring.box_layout``). Warp w takes the 16-row half ``w % 2`` and the 64-column quarter
``w // 2``. Lane (g, c) = (lane // 4, lane % 4) takes units ``2c`` and ``2c + 1`` of that
quarter for MMA rows g and g + 8, and input row g. A unit is one 16-byte load and feeds
two MMAs. Rows past the tokens present point at any valid row; their outputs are discarded.
Input rows have a stride of 4 mod 32 words (``constants.X_PAD``) so two tokens' units in
one phase use disjoint banks. ``finish`` sums the four quarters' partial tiles in order;
thread t ends with tile row ``t // 8`` against token ``t % 8``.
"""

import cutlass
from cutlass import Float32, Int32, cute
from cutlass.cutlass_dsl import T, dsl_user_op

from .constants import MMA_N
from .regmath import inline_asm, load_words16


@dsl_user_op
def mma_bf16(acc, a, b, *, loc=None, ip=None) -> list:
    """``acc += A B`` of one ``mma.sync.m16n8k16`` with bf16 operands and fp32 accumulators:
    ``a`` the lane's 4 A registers, ``b`` its 2 B registers, ``acc`` its 4 accumulators."""
    out = inline_asm(
        [T.f32()] * 4,
        [*(Float32(x) for x in acc), *(Int32(x) for x in a), *(Int32(x) for x in b)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$8, $9, $10, $11}, {$12, $13}, {$4, $5, $6, $7};",
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r",
        loc,
        ip,
    )
    return [Float32(v) for v in out]


@cute.jit
def tile_rows(warp, lane):
    """The tile rows of the lane's MMA rows g and g + 8."""
    row = lane // 4 + 16 * (warp % 2)
    return row, row + 8


@cute.jit
def token_row(xrows, lane):
    """The input row of the lane's token g (``xrows``: MMA_N rows)."""
    g = lane // 4
    row = Int32(xrows[0])
    for i in cutlass.range_constexpr(1, MMA_N):
        row = cutlass.select_(g == i, Int32(xrows[i]), row)
    return row


@cute.jit
def lane_units(quarter, lane):
    """The lane's two units of each 256 columns (of the 32 8-column units)."""
    return [8 * quarter + 2 * (lane % 4) + i for i in range(2)]


@cute.jit
def mma_unit(acc, a0, a1, b):
    """The two MMAs of one unit: A rows g, g + 8 (``a0``, ``a1``: 4 words each), B ``b``."""
    acc = mma_bf16(acc, (a0[0], a1[0], a0[1], a1[1]), (b[0], b[1]))
    return mma_bf16(acc, (a0[2], a1[2], a0[3], a1[3]), (b[2], b[3]))


@cute.jit
def gemv_bf16(w, xs, xrows, col0, k_tiles: cutlass.Constexpr, warp, lane):
    """The lane's accumulators of one tile of bf16 weights (``k_tiles`` 256-column stages of
    the weight ring ``w``) against the xs rows ``xrows`` from column ``col0``; returns ``(acc,
    w)`` for ``finish``."""
    quarter = warp // 2
    r0, r1 = tile_rows(warp, lane)
    xrow = token_row(xrows, lane)
    acc = [Float32(0.0)] * 4
    for kt in cutlass.range(k_tiles, unroll_full=True):
        with w.consume() as h:
            boxes = h.view("WS")  # (ROWS, BOX, boxes): the quarter's columns are box ``quarter``
            for unit in lane_units(quarter, lane):
                a0 = load_words16(boxes[r0, None, quarter], unit % 8 * 8)
                a1 = load_words16(boxes[r1, None, quarter], unit % 8 * 8)
                b = load_words16(xs[xrow, None], col0 + kt * 256 + unit * 8)
                acc = mma_unit(acc, a0, a1, b)
    return acc, w


@cute.jit
def finish(acc, dbuf, csync, warp, lane, tid):
    """Thread ``tid``'s value of the tile: row ``tid // 8`` against token ``tid % 8``, the sum
    of the four quarters' accumulators in quarter order through ``dbuf`` (DBUF_FLOATS fp32).
    Every compute thread calls it; its barriers also order the buffer's reuse."""
    csync.sync()  # the last tile's readers are done
    store_partials(acc, dbuf, warp, lane)
    csync.sync()
    return partial_sum(dbuf, tid // MMA_N, tid % MMA_N)


@cute.jit
def store_partials(acc, dbuf, warp, lane):
    """``finish``'s first half: the lane's accumulators to its quarter's partial tile in
    ``dbuf`` (DBUF_FLOATS fp32), unsynchronized."""
    quarter = warp // 2
    c = lane % 4
    r0, r1 = tile_rows(warp, lane)
    for k in cutlass.range_constexpr(2):
        dbuf[(quarter * 32 + r0) * MMA_N + 2 * c + k] = acc[k]
        dbuf[(quarter * 32 + r1) * MMA_N + 2 * c + k] = acc[2 + k]


@cute.jit
def partial_sum(dbuf, row, token):
    """``finish``'s second half: tile row ``row`` against ``token``, the four quarters'
    partials in ``dbuf`` summed in quarter order (after a barrier past ``store_partials``)."""
    v = dbuf[row * MMA_N + token]
    for q in cutlass.range_constexpr(1, 4):
        v = v + dbuf[(q * 32 + row) * MMA_N + token]
    return v
