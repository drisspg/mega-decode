"""FlashAttention steps over K/V tiles staged in shared memory, with warp MMA.

A CTA's threads copy K/V tiles into shared memory, with cp.async (``stage_rows``) or
through registers (``fetch_rows``, ``store_rows``). Each warp keeps 16 query rows in
registers as A operands and streams a tile through
``tile_scores`` (16 x 128 @ 128 x tile), the caller's logits, ``softmax_row`` and
``tile_accumulate`` (16 x tile @ tile x 128), all on ``mma.sync.m16n8k16``, so both
SM100 and SM121 run it. Lane (g, c) owns rows g and g + 8 and columns 2c and 2c + 1
of each 8-column strip: four lanes reduce a row, and pairs of adjacent score strips
become the A registers of the second product without a shuffle.

The caller owns the mask, logit scale (or ``prescale``, which ``softmax_row`` fuses into
its max scan), sink and rounding of the output. Probabilities are rounded to bf16 for
the second product; statistics and outputs stay in fp32.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.cute.nvgpu.cpasync import CopyG2SOp

from .act_quant import pack_bf16x2
from .attention import EMPTY_MAX, lane_scales
from .constants import HEAD_DIM, LOG2E
from .multi_gemv import ldmatrix_x4, mma_bf16
from .regmath import group_reduce, group_sum, load_frag

CHUNKS = HEAD_DIM // 8  # 16-byte chunks per row
PARTIAL_ROW = HEAD_DIM + 4  # Numerator, max, denominator; 16-byte aligned rows.


def tile_layout(rows: int) -> cute.Layout:
    """Shared-memory layout of ``rows`` bf16 rows of one head: (8, chunk, row).

    The layout omits the swizzle: ``stage_rows`` and ``tile_matrix`` XOR each chunk with
    ``row % 8``, and any other writer of the tile must apply the same XOR.
    """
    return cute.make_layout((8, CHUNKS, rows))


@cute.jit
def stage_rows(
    src, dst, first, end, tid, threads: cutlass.Constexpr, *, aligned: cutlass.Constexpr = False
):
    """Issue cp.async copies of rows ``first ..`` of ``src`` (row, HEAD_DIM) into ``dst``.

    ``aligned`` requires every source row to start on a 16-byte boundary.
    Needs ``first < end``. Rows from ``end`` on replicate the last valid row: zero
    probabilities do not neutralize NaN padding in V. Each 16-byte chunk is XORed with
    ``row % 8`` so ldmatrix hits distinct bank groups. The caller commits the group.
    """
    atom = cute.make_copy_atom(CopyG2SOp(), BFloat16, num_bits_per_copy=128)
    rows = dst.shape[2]
    if cutlass.const_expr(threads % CHUNKS or rows * CHUNKS % threads):
        raise ValueError(f"{threads} threads cannot evenly copy {rows} rows of {CHUNKS} chunks")
    for i in cutlass.range(rows * CHUNKS // threads, unroll=4):
        row, col = tile_chunk(i, tid, threads)
        src_row = src[cutlass.min(first + row, end - 1), None]
        vec = cute.local_tile(src_row, (8,), (col,))
        dest = dst[None, col ^ (row & 7), row]
        if cutlass.const_expr(aligned):  # noqa: SIM114 - specialize out the runtime check
            cute.copy(atom, cute.make_tensor(vec.iterator.align(16), vec.layout), dest)
        elif (vec.iterator.toint() & 15) == 0:
            cute.copy(atom, cute.make_tensor(vec.iterator.align(16), vec.layout), dest)
        else:
            cute.autovec_copy(vec, dest)


def tile_chunk(i, tid, threads: cutlass.Constexpr):
    """The row and 16-byte chunk of a thread's i-th copy into a tile."""
    return i * (threads // CHUNKS) + tid // CHUNKS, tid % CHUNKS


@cute.jit
def fetch_rows(src, first, end, frag, tid, threads: cutlass.Constexpr):
    """Load a thread's chunks of the tile of rows ``first ..`` of ``src`` into ``frag``.

    ``frag`` is (copies, 8) bf16 registers, ``store_rows`` writes them into the tile, and
    rows from ``end`` on replicate the last valid row as in ``stage_rows``. Staging through
    registers keeps cp.async out of a kernel: with it, ptxas pads every CTA fence.
    """
    for i in cutlass.range_constexpr(frag.shape[0]):
        row, col = tile_chunk(i, tid, threads)
        src_row = src[cutlass.min(first + row, end - 1), None]
        frag[i, None].store(load_frag(src_row, 8 * col, 8).load())


@cute.jit
def store_rows(frag, dst, tid, threads: cutlass.Constexpr):
    """Store a thread's ``fetch_rows`` registers into the tile ``dst``, swizzled as ``stage_rows``."""
    for i in cutlass.range_constexpr(frag.shape[0]):
        row, col = tile_chunk(i, tid, threads)
        cute.autovec_copy(frag[i, None], dst[None, col ^ (row & 7), row])


@cute.jit
def ring_tiles(ring, layout, tile, stages: cutlass.Constexpr):
    """Key and value tiles of ring slot ``tile % stages``, each ``layout`` (a ``tile_layout``)."""
    elems = cute.cosize(layout)
    slot = (ring + (tile % stages) * 2 * elems).align(16)
    return cute.make_tensor(slot, layout), cute.make_tensor((slot + elems).align(16), layout)


@cute.jit
def tile_matrix(tile, row, col, lane, trans: cutlass.Constexpr, last=None, rows=None):
    """Four 8x8 quadrants of a 16x16 matrix, top/bottom of the left then right half.

    ``rows`` replaces the 16 consecutive tile rows from ``row``, a multiple of 16: element
    ``row // 16`` is the tile row that this lane, one of the two sharing ``lane % 16``, reads.
    """
    r = row + lane % 16 if cutlass.const_expr(rows is None) else rows[row // 16]
    c = col // 8 + lane // 16
    if cutlass.const_expr(last is not None):
        r = cutlass.min(r, last)
    if cutlass.const_expr(last is not None or rows is not None):
        return ldmatrix_x4(tile[None, c ^ (r & 7), r], trans)
    return ldmatrix_x4(tile[None, c ^ (lane & 7), r], trans)


@cute.jit
def query_words(row_g, row_g8, lane):
    """A registers of query rows g and g + 8 (1-D, HEAD_DIM bf16) for each 16-dim step."""
    c = lane % 4
    words = []
    for k in cutlass.range_constexpr(HEAD_DIM // 16):
        step = []
        for half in cutlass.range_constexpr(2):
            for row in (row_g, row_g8):
                pair = load_frag(row, 16 * k + 8 * half + 2 * c, 2)
                step.append(cute.recast_tensor(pair, Int32)[0])
        words.append(step)
    return words


@cute.jit
def tile_scores(q, keys, lane, rows=None):
    """Raw fp32 scores of the warp's 16 rows against a staged key tile: [strip][4].

    With ``rows`` (``tile_matrix``), against those rows of ``keys``, 16 per element.
    """
    tile = keys.shape[2] if cutlass.const_expr(rows is None) else 16 * len(rows)
    scores = [[Float32(0.0)] * 4 for _ in range(tile // 8)]
    for k in cutlass.range_constexpr(HEAD_DIM // 16):
        a = [q[k][j] for j in range(4)]
        for n in cutlass.range_constexpr(tile // 16):
            b = tile_matrix(keys, 16 * n, 16 * k, lane, False, rows=rows)
            for j in cutlass.range_constexpr(2):
                scores[2 * n + j] = mma_bf16(scores[2 * n + j], a, (b[j], b[j + 2]))
    return scores


@cute.jit
def softmax_row(logits, h: cutlass.Constexpr, maximum, total, out, probs,
                prescale: cutlass.Constexpr = None):  # fmt: skip
    """Fold the logits (2, strips) of row ``g + 8 h`` in log2 units into its statistics.

    ``prescale`` first multiplies each logit in place. Rescale the row's fp32 outputs and
    write its bf16 probabilities into the A registers ``probs`` (strips // 2, 4).
    ``maximum[h]`` must start finite (a sink or ``attention.EMPTY_MAX``): from ``-inf``, a
    fully masked tile gives ``exp2(-inf - -inf)``, which is NaN.
    """
    strips = logits.shape[1]
    mx = maximum[h]
    for n in cutlass.range_constexpr(strips):
        for j in cutlass.range_constexpr(2):
            if cutlass.const_expr(prescale is not None):
                logits[j, n] *= prescale
            mx = cute.arch.fmax(mx, logits[j, n])
    mx = group_reduce(cute.arch.fmax, mx, 4)
    alpha = cute.math.exp2(maximum[h] - mx)
    part = Float32(0.0)
    for n in cutlass.range_constexpr(strips):
        p0 = cute.math.exp2(logits[0, n] - mx)
        p1 = cute.math.exp2(logits[1, n] - mx)
        probs[n // 2, 2 * (n % 2) + h] = pack_bf16x2(p0, p1)
        part = part + (p0 + p1)
    maximum[h] = mx
    total[h] = total[h] * alpha + group_sum(part, 4)
    for n in cutlass.range_constexpr(out.shape[0]):
        for j in cutlass.range_constexpr(2):
            out[n, 2 * h + j] *= alpha


@cute.jit
def tile_accumulate(probs, values, out, lane, col=0, last=None, rows=None):
    """Add probabilities (A registers) times a staged value tile to the fp32 outputs.

    ``out`` (value columns // 8, 4) holds the value columns from ``col``, a multiple of 16.
    ``rows`` selects tile rows as in ``tile_scores``.
    """
    for k in cutlass.range_constexpr(probs.shape[0]):
        a = [probs[k, j] for j in range(4)]
        for n in cutlass.range_constexpr(out.shape[0] // 2):
            b = tile_matrix(values, 16 * k, col + 16 * n, lane, True, last, rows)
            for j in cutlass.range_constexpr(2):
                acc = [out[2 * n + j, e] for e in range(4)]
                acc = mma_bf16(acc, a, (b[2 * j], b[2 * j + 1]))
                for e in cutlass.range_constexpr(4):
                    out[2 * n + j, e] = acc[e]


@cute.jit
def fold_tile(qa, keys, values, first, windows, maximum, total, out, lane, c, dims):
    """Fold a staged tile of the keys from ``first`` into the warp's softmax states.

    Row ``g + 8 h`` sees the keys of the half-open range ``windows[h]``. ``out`` holds the head
    dims from ``dims``. Rows past the last valid key must replicate a finite one. ``c`` is
    ``lane % 4``, computed once outside the caller's loop over tiles.
    """
    strips = keys.shape[2] // 8
    scores = tile_scores(qa, keys, lane)
    probs = cute.make_rmem_tensor((strips // 2, 4), Int32)
    for h in cutlass.range_constexpr(2):
        lo, hi = windows[h]
        logits = cute.make_rmem_tensor((2, strips), Float32)
        for n in cutlass.range_constexpr(strips):
            for j in cutlass.range_constexpr(2):
                key = first + 8 * n + 2 * c + j
                x = scores[n][2 * h + j] * (LOG2E * HEAD_DIM**-0.5)
                logits[j, n] = x if (key >= lo) & (key < hi) else -Float32.inf
        softmax_row(logits, h, maximum, total, out, probs)
    tile_accumulate(probs, values, out, lane, dims)


@cute.jit
def store_partial(dst, h: cutlass.Constexpr, maximum, total, out, c, dims):
    """Publish the state of row ``g + 8 h`` in ``dst`` (PARTIAL_ROW fp32), for ``merge_split``."""
    for n in cutlass.range_constexpr(out.shape[0]):
        pair = cute.make_rmem_tensor((2,), Float32)
        pair[0], pair[1] = out[n, 2 * h], out[n, 2 * h + 1]
        cute.autovec_copy(pair, cute.local_tile(dst, (2,), ((dims + 8 * n) // 2 + c,)))
    if (c == 0) & (dims == 0):
        dst[HEAD_DIM], dst[HEAD_DIM + 1] = maximum[h], total[h]


@cute.jit
def merge_split(lane, rows, splits, out, limit: cutlass.Constexpr):
    """Merge one (token, head) row's split states in a warp and store it in BF16.

    ``rows`` is (PARTIAL_ROW, limit) FP32 and ``out`` the head's HEAD_DIM outputs.
    """
    # Issue every split's loads, clamped to the last split, before the first shuffle.
    vecs = [load_frag(rows[None, cutlass.min(Int32(s), splits - 1)], 4 * lane, 4)
            for s in range(limit)]  # fmt: skip
    mine = rows[None, cutlass.min(lane, splits - 1)]
    m = cutlass.select_(lane < splits, mine[HEAD_DIM], Float32(EMPTY_MAX))
    den = cutlass.select_(lane < splits, mine[HEAD_DIM + 1], Float32(0))
    scale, den = lane_scales(m, den)
    merged = cute.make_rmem_tensor((4,), Float32)
    merged.fill(0.0)
    for s in cutlass.range_constexpr(limit):
        weight = cutlass.select_(s < splits, cute.arch.shuffle_sync(scale, offset=s), Float32(0))
        for e in cutlass.range_constexpr(4):
            merged[e] = merged[e] + vecs[s][e] * weight
    dst = cute.local_tile(out, (4,), (lane,))
    dst.store((merged.load() * (1.0 / den)).to(BFloat16))
