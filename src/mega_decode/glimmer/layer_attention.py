"""Glimmer attention inside the persistent layer's compute role.

Prepare normalizes Q in place and appends K/V; the caller publishes all three at a
full-grid barrier before attend reads them. A warp shares one KV stream across up
to eight query heads of a single token, so they have identical masks. Each step
computes Q Kᵀ (8 x 16, reducing 128) and Vᵀ Pᵀ (128 x 8, reducing 16) in registers.
"""

import cutlass
from attn_gym.warpdrive import Local
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.constants import COMPUTE_WARPS, HEAD_DIM, LOG2E
from mega_decode.megakernel.multi_gemv import mma_bf16, mma_unit
from mega_decode.megakernel.regmath import (
    bf16_round,
    group_reduce,
    group_sum,
    load_frag,
    load_words16,
)


@cute.jit
def _norm_rope(src, dst, head, lane, pos, freq, weight, eps: cutlass.Constexpr,
               scale: cutlass.Constexpr, rope):  # fmt: skip
    # Lane l owns l, l+32 and their rotate-half partners l+64, l+96.
    base = head * HEAD_DIM + lane
    x = cute.make_rmem_tensor((4,), Float32)
    squares = Float32(0)
    for i in cutlass.range_constexpr(4):
        x[i] = Float32(src[base + 32 * i])
        squares += x[i] * x[i]
    inv = cute.math.rsqrt(group_sum(squares, 32) * (1.0 / HEAD_DIM) + eps)
    for i in cutlass.range_constexpr(4):
        # Assistant RMSNorm applies its learned weight *after* rounding to BF16.
        x[i] = bf16_round(x[i] * inv)
        if cutlass.const_expr(weight is not None):
            x[i] = bf16_round(x[i] * Float32(weight[lane + 32 * i]))
        if cutlass.const_expr(scale != 1.0):
            x[i] = bf16_round(x[i] * scale)
    if rope != 0:
        for i in cutlass.range_constexpr(2):
            angle = Float32(pos) * freq[lane + 32 * i]
            c, s = bf16_round(cute.math.cos(angle)), bf16_round(cute.math.sin(angle))
            a, b = x[i], x[i + 2]
            x[i] = bf16_round(a * c) - bf16_round(b * s)
            x[i + 2] = bf16_round(b * c) + bf16_round(a * s)
    for i in cutlass.range_constexpr(4):
        dst[base + 32 * i] = BFloat16(x[i])


@cute.jit
def prepare(me: Local, q, k, v, keys, values, pos, freq, q_norm, k_norm,
            nq: cutlass.Constexpr, nkv: cutlass.Constexpr, tokens,
            eps: cutlass.Constexpr, scale: cutlass.Constexpr, rope):  # fmt: skip
    """Append consecutive rows starting at pos[0]. All head axes are flattened."""
    warp = cute.arch.block_idx()[0] * me.warps + me.warp
    stride = cute.arch.grid_dim()[0] * me.warps
    start = Int32(pos[0])
    for i in cutlass.range(warp, tokens * nq, stride, unroll=1):
        t = i // nq
        row = q[t, None]
        _norm_rope(row, row, i % nq, me.lane, start + t, freq, q_norm, eps, scale, rope)
    for i in cutlass.range(warp, tokens * nkv, stride, unroll=1):
        t, head = i // nkv, i % nkv
        slot = start + t
        _norm_rope(k[t, None], keys[slot, None], head, me.lane, slot, freq, k_norm, eps, 1.0, rope)
        tile = head * 32 + me.lane
        cute.autovec_copy(
            cute.local_tile(v[t, None], (4,), (tile,)),
            cute.local_tile(values[slot, None], (4,), (tile,)),
        )


@cute.jit
def _probabilities(query, keys, base, end, c, maximum, denom):
    """Lane (g, c) scores query g against key pairs 2c and 8+2c within the tile."""
    # Only the low eight rows of each m16n8k16 are needed. Q and K use the
    # same channel permutation so both operands load in contiguous BF16x8s.
    scores = [[Float32(0)] * 4 for _ in range(2)]
    for j in cutlass.range_constexpr(4):
        for b in cutlass.range_constexpr(2):
            scores[b] = mma_unit(scores[b], query[j], [Int32(0)] * 4, keys[b][j])
    new_max = maximum
    for b in cutlass.range_constexpr(2):
        for e in cutlass.range_constexpr(2):
            x = scores[b][e] * (LOG2E * HEAD_DIM**-0.5)
            scores[b][e] = x if base + 8 * b + 2 * c + e < end else -Float32.inf
            new_max = cute.arch.fmax(new_max, scores[b][e])
    new_max = group_reduce(cute.arch.fmax, new_max, 4)
    scale = cute.math.exp2(maximum - new_max)
    denom = denom * scale
    probs = []
    for b in cutlass.range_constexpr(2):
        p0 = cute.math.exp2(scores[b][0] - new_max)
        p1 = cute.math.exp2(scores[b][1] - new_max)
        probs.append(pack_bf16x2(p0, p1))
        denom += p0 + p1
    return probs, new_max, denom, scale


@cute.jit
def _accumulate(acc, values, probs, scale, c):
    # P is already in the B operand's layout. As in Qwen4's value_mma, lane
    # (g, c) now owns heads 2c and 2c+1, hence the shuffles of the row scales.
    scales = [cute.arch.shuffle_sync(scale, offset=4 * (2 * c + e)) for e in range(2)]
    for j in cutlass.range_constexpr(8):
        words = []
        for b in cutlass.range_constexpr(2):
            for m in cutlass.range_constexpr(2):
                pair = cute.make_rmem_tensor((2,), BFloat16)
                for e in cutlass.range_constexpr(2):
                    pair[e] = values[2 * b + e][m][j]
                words.append(cute.recast_tensor(pair, Int32)[0])
        partial = [acc[j][x] * scales[x % 2] for x in range(4)]
        acc[j] = mma_bf16(partial, words, probs)
    return acc


# Eight warps each publish (max, denominator) and 128 FP32 channels per head.
SPLIT_FLOATS = COMPUTE_WARPS * 8 * (2 + HEAD_DIM)


@cute.jit
def _merge(me, db, sync: cutlass.Constexpr, maximum, denom, acc, head0, stop, gate, out):
    # Keep the MMA layout: lane (g,c) owns columns 8g+j and 64+8g+j of
    # heads 2c and 2c+1. After the barrier warp j reduces those columns.
    g, c = me.lane // 4, me.lane % 4
    stats = cute.make_tensor(db.iterator, cute.make_layout((2, 8, COMPUTE_WARPS)))
    partial = cute.make_tensor(
        db.iterator + cute.size(stats), cute.make_layout((32, 4, 8, COMPUTE_WARPS))
    )
    total = group_sum(denom, 4)
    if c == 0:
        stats[0, g, me.warp] = maximum
        stats[1, g, me.warp] = total
    for j in cutlass.range_constexpr(8):
        for z in cutlass.range_constexpr(4):
            partial[me.lane, z, j, me.warp] = acc[j][z]
    sync()
    for e in cutlass.range_constexpr(2):
        h = 2 * c + e
        high = -Float32.inf
        for s in cutlass.range_constexpr(COMPUTE_WARPS):
            high = cute.arch.fmax(high, stats[0, h, s])
        # At least the first split sees a key. Empty splits have max=-inf
        # and zeros for both the denominator and the unnormalized output.
        den = Float32(0)
        merged = [Float32(0), Float32(0)]
        for s in cutlass.range_constexpr(COMPUTE_WARPS):
            scale = cute.math.exp2(stats[0, h, s] - high)
            den += scale * stats[1, h, s]
            for m in cutlass.range_constexpr(2):
                merged[m] += scale * partial[me.lane, 2 * m + e, me.warp, s]
        if head0 + h < stop:
            for m in cutlass.range_constexpr(2):
                col = (head0 + h) * HEAD_DIM + 64 * m + 8 * g + me.warp
                value = BFloat16(merged[m] / den)
                sigmoid = BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gate[col]))))
                out[col] = BFloat16(Float32(value) * Float32(sigmoid))
    # Another task on this CTA can reuse the partials before the next grid sync.
    sync()


@cute.jit
def attend(me: Local, q, keys, values, pos, gate, out, nq: cutlass.Constexpr,
           nkv: cutlass.Constexpr, tokens, window, draft: cutlass.Constexpr, db,
           sync: cutlass.Constexpr):  # fmt: skip
    """Target counts the query in its window. Draft includes distance window on both sides."""
    # With split KV each CTA owns a task and all compute warps enter the
    # same barriers. Otherwise deal one task to each warp, CTA first.
    task, stride = cute.arch.block_idx()[0], cute.arch.grid_dim()[0]
    if cutlass.const_expr(db is None):
        task += me.warp * stride
        stride *= me.warps
    group = nq // nkv
    tiles = (group + 7) // 8
    start = Int32(pos[0])
    g, c = me.lane // 4, me.lane % 4
    for i in cutlass.range(task, tokens * nkv * tiles, stride, unroll=1):
        t, kvh = i // (nkv * tiles), (i // tiles) % nkv
        head0 = kvh * group + (i % tiles) * 8
        stop = (kvh + 1) * group
        position = start + t
        if cutlass.const_expr(draft):
            first = cutlass.max(Int32(0), position - window)
            end = cutlass.min(start + tokens, position + window + 1)
        else:
            end = position + 1
            first = cutlass.max(Int32(0), end - window)

        h = cutlass.min(head0 + g, stop - 1)
        query = [load_words16(q[t, None], h * HEAD_DIM + 32 * j + 8 * c) for j in range(4)]
        maximum = -Float32.inf
        denom = Float32(0)
        acc = [[Float32(0)] * 4 for _ in range(8)]
        if cutlass.const_expr(db is not None):
            first += me.warp * 16
        step = 16 if cutlass.const_expr(db is None) else 16 * COMPUTE_WARPS
        for base in cutlass.range(first, end, step, unroll=1):
            # Clamp both operands to the last visible row: zero probability
            # would not neutralize a NaN in a rejected suffix of V.
            k, v = [], []
            for b in cutlass.range_constexpr(2):
                key = keys[cutlass.min(base + 8 * b + g, end - 1), None]
                k.append([load_words16(key, kvh * HEAD_DIM + 32 * j + 8 * c) for j in range(4)])
                for e in cutlass.range_constexpr(2):
                    value = values[cutlass.min(base + 8 * b + 2 * c + e, end - 1), None]
                    v.append(
                        [load_frag(value, kvh * HEAD_DIM + 64 * m + 8 * g, 8) for m in range(2)]
                    )
            # Prefetch the next stripe, or four tiles ahead on the single-warp path.
            ahead = cutlass.min(end - 1, base + max(64, step) + me.lane // 2)
            col = kvh * HEAD_DIM + 64 * (me.lane % 2)
            for cache in (keys, values):
                cute.arch.prefetch((cache[ahead, None].iterator + col).llvm_ptr, cache_level="L2")
            probs, maximum, denom, scale = _probabilities(query, k, base, end, c, maximum, denom)
            acc = _accumulate(acc, v, probs, scale, c)

        if cutlass.const_expr(db is not None):
            _merge(me, db, sync, maximum, denom, acc, head0, stop, gate[t, None], out[t, None])
        else:
            recip = 1.0 / group_sum(denom, 4)
            for e in cutlass.range_constexpr(2):
                head = head0 + 2 * c + e
                inv = cute.arch.shuffle_sync(recip, offset=4 * (2 * c + e))
                if head < stop:
                    for m in cutlass.range_constexpr(2):
                        tile = head * 16 + m * 8 + g
                        frag = cute.make_rmem_tensor((8,), Float32)
                        for j in cutlass.range_constexpr(8):
                            frag[j] = acc[j][2 * m + e]
                        result = (frag.load() * inv).to(BFloat16)
                        if cutlass.const_expr(not draft):
                            x = cute.local_tile(gate[t, None], (8,), (tile,)).load().to(Float32)
                            result = result * (1.0 / (1.0 + cute.math.exp(-x))).to(BFloat16)
                        cute.local_tile(out[t, None], (8,), (tile,)).store(result)
