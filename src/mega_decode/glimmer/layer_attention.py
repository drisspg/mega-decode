"""Glimmer attention inside the persistent layer's compute role.

Prepare normalizes Q in place and appends K/V; the caller publishes those writes
before attend reads them. A warp shares one KV stream across up to eight
query heads of a single token, so they have identical masks. Each step
computes Q Kᵀ (8 x 16, reducing 128) and Vᵀ Pᵀ (128 x 8, reducing 16) in registers.
"""

from dataclasses import dataclass

import cutlass
from attn_gym.warpdrive import Local
from cutlass import BFloat16, Boolean, Float32, Int32, cute

from mega_decode.glimmer import layer_quant
from mega_decode.glimmer.layer_sync import COUNTER_STRIDE
from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.attention import symmetric_window, window_first
from mega_decode.megakernel.constants import COMPUTE_WARPS, HEAD_DIM, LOG2E
from mega_decode.megakernel.multi_gemv import mma_bf16, mma_unit
from mega_decode.megakernel.regmath import (
    bf16_round,
    group_reduce,
    group_sum,
    load_frag,
    load_words16,
)
from mega_decode.megakernel.rope import hf_bf16_angle, hf_bf16_rotate


@cute.jit
def rope_pair(pos, freq, lane, i: cutlass.Constexpr):
    return hf_bf16_angle(Float32(pos), freq[lane + 32 * i])


@cute.jit
def _norm_rope(src, dst, head, lane, pos, freq, weight, eps: cutlass.Constexpr,
               scale: cutlass.Constexpr, rope, rotation=None):  # fmt: skip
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
            if cutlass.const_expr(rotation is None):
                c, s = rope_pair(pos, freq, lane, i)
            else:
                c, s = rotation[i, 0], rotation[i, 1]
            a, b = x[i], x[i + 2]
            x[i] = hf_bf16_rotate(a, b, c, s, upper=False)
            x[i + 2] = hf_bf16_rotate(b, a, c, s, upper=True)
    for i in cutlass.range_constexpr(4):
        dst[base + 32 * i] = BFloat16(x[i])


@cute.jit
def _append_kv(me, k, v, keys, values, start, freq, weight, eps: cutlass.Constexpr,
               rope, token, head, rotation=None):  # fmt: skip
    slot = start + token
    _norm_rope(
        k[token, None],
        keys[slot, None],
        head,
        me.lane,
        slot,
        freq,
        weight,
        eps,
        1.0,
        rope,
        rotation,
    )
    tile = head * 32 + me.lane
    cute.autovec_copy(
        cute.local_tile(v[token, None], (4,), (tile,)),
        cute.local_tile(values[slot, None], (4,), (tile,)),
    )


@cute.jit
def prepare_block(me: Local, q, k, v, keys, values, pos, freq, q_norm, k_norm,
                  nq: cutlass.Constexpr, nkv: cutlass.Constexpr, tokens: cutlass.Constexpr,
                  eps: cutlass.Constexpr, scale: cutlass.Constexpr, rope):  # fmt: skip
    """Deal Q and KV together on grids with at least tokens * (nq + nkv) compute warps."""
    task = me.warp * cute.arch.grid_dim()[0] + cute.arch.block_idx()[0]
    start = Int32(pos[0])
    if task < tokens * nq:
        t = task // nq
        row = q[t, None]
        _norm_rope(row, row, task % nq, me.lane, start + t, freq, q_norm, eps, scale, rope)
    elif task < tokens * (nq + nkv):
        i = task - tokens * nq
        _append_kv(me, k, v, keys, values, start, freq, k_norm, eps, rope, i // nkv, i % nkv)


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
        _append_kv(me, k, v, keys, values, start, freq, k_norm, eps, rope, i // nkv, i % nkv)


@cute.jit
def _probabilities(query, keys, base, end, c, maximum, denom):
    """Lane (g, c) scores query g against key pairs 2c and 8+2c within the tile."""
    # Only the low eight rows of each m16n8k16 are needed. Q and K use the
    # same channel permutation so both operands load in contiguous BF16x8s.
    scores = [[Float32(0)] * 4 for _ in range(2)]
    for j in cutlass.range_constexpr(4):
        for b in cutlass.range_constexpr(2):
            scores[b] = mma_unit(scores[b], query[j], [Int32(0)] * 4, keys[b][j])
    masked = []
    high = maximum
    for b in cutlass.range_constexpr(2):
        for e in cutlass.range_constexpr(2):
            x = scores[b][e] * (LOG2E * HEAD_DIM**-0.5)
            masked.append(x if base + 8 * b + 2 * c + e < end else -Float32.inf)
            high = cute.arch.fmax(high, masked[-1])
    return online_softmax(masked, high, maximum, denom)


@cute.jit
def online_softmax(scores, high, maximum, denom):
    """Update one 16-key tile. Each lane holds two pairs, eight keys apart.

    Keep the denominator in FP32; only the PV operands round to BF16.
    """
    new_max = group_reduce(cute.arch.fmax, high, 4)
    scale = cute.math.exp2(maximum - new_max)
    denom = denom * scale
    probs = []
    for b in cutlass.range_constexpr(2):
        p0 = cute.math.exp2(scores[2 * b] - new_max)
        p1 = cute.math.exp2(scores[2 * b + 1] - new_max)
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


@dataclass(frozen=True)
class KVPair:
    """Two resident CTAs split one task, retaining the original CTA as its sole writer.

    Only thread 0 of each CTA accesses the task's flag. The owner publishes prepared
    Q/K/V and gate with 1; its helper publishes its partial with 0. Each exchange stays
    inside one co-resident launch, and stream-ordered launches leave every flag at 0,
    so no epoch is needed. This breaks if a launch aborts midway or two concurrent
    grids share state.
    """

    task: Int32
    enabled: Boolean
    helper: Boolean
    flags: cute.Pointer
    storage: cute.Tensor

    @property
    def flag(self):
        return self.flags + self.task * COUNTER_STRIDE

    @cute.jit
    def publish(self, value: cutlass.Constexpr):
        cute.arch.store(self.flag, Int32(value), sem="release", scope="gpu")

    @cute.jit
    def wait(self, value: cutlass.Constexpr):
        while cute.arch.load(self.flag, Int32, sem="acquire", scope="gpu") != value:
            pass

    @cute.jit
    def prepare(self, me, sync: cutlass.Constexpr):
        if self.enabled:
            if self.helper:
                if me.tid == 0:
                    self.wait(1)
                sync()
            elif me.tid == 0:
                self.publish(1)

    @cute.jit
    def combine(self, me, sync: cutlass.Constexpr, high, den, merged):
        # The owner's four channels per lane have the same layout in both CTAs.
        # The MLP cannot reuse this scratch until O has consumed all 64 outputs.
        if self.enabled:
            vec = cute.make_rmem_tensor((4,), Float32)
            buf = self.storage[None, me.tid, None, self.task]
            if self.helper:
                for j in cutlass.range_constexpr(4):
                    vec[j] = merged[j]
                cute.autovec_copy(vec, buf[None, 0])
                buf[0, 1], buf[1, 1] = high, den
                sync()
                if me.tid == 0:
                    self.publish(0)
            else:
                if me.tid == 0:
                    self.wait(0)
                sync()
                cute.autovec_copy(buf[None, 0], vec)
                other = buf[0, 1]
                peak = cute.arch.fmax(high, other)
                a, b = cute.math.exp2(high - peak), cute.math.exp2(other - peak)
                den = a * den + b * buf[1, 1]
                for j in cutlass.range_constexpr(4):
                    merged[j] = a * merged[j] + b * vec[j]
        return den, merged


@cute.jit
def _merge(
    me, db, sync: cutlass.Constexpr, maximum, denom, acc, head0, stop, gate, out, scale_out, pair
):
    # Each lane (g,c) in a producing warp owns 8 channels in each half
    # of heads 2c and 2c+1. Transpose (half, head parity, 4-channel group)
    # into the consumer warp index so four channels share one softmax merge.
    g, c = me.lane // 4, me.lane % 4
    h = 2 * c + (me.warp // 2) % 2
    col = (
        cutlass.min(head0 + h, stop - 1) * HEAD_DIM
        + 64 * (me.warp // 4)
        + 8 * g
        + 4 * (me.warp % 2)
    )
    gates = load_frag(gate, col, 4)
    stats = cute.make_tensor(db.iterator, cute.make_layout((2, 8, COMPUTE_WARPS)))
    partial = cute.make_tensor(
        db.iterator + cute.size(stats), cute.make_layout((4, 32, 8, COMPUTE_WARPS))
    )
    total = group_sum(denom, 4)
    if c == 0:
        stats[0, g, me.warp] = maximum
        stats[1, g, me.warp] = total
    for w in cutlass.range_constexpr(8):
        frag = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            frag[j] = acc[(w % 2) * 4 + j][w // 2]
        cute.autovec_copy(frag, partial[None, me.lane, w, me.warp])
    sync()
    # The first split sees at least one key. Empty splits have max=-inf
    # and zeros for both the denominator and the unnormalized output.
    high = -Float32.inf
    for s in cutlass.range_constexpr(COMPUTE_WARPS):
        high = cute.arch.fmax(high, stats[0, h, s])
    den = Float32(0)
    merged = [Float32(0)] * 4
    for s in cutlass.range_constexpr(COMPUTE_WARPS):
        scale = cute.math.exp2(stats[0, h, s] - high)
        den += scale * stats[1, h, s]
        vec = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(partial[None, me.lane, me.warp, s], vec)
        for j in cutlass.range_constexpr(4):
            merged[j] += scale * vec[j]
    writer = head0 + h < stop
    if cutlass.const_expr(pair is not None):
        den, merged = pair.combine(me, sync, high, den, merged)
        writer = writer & (not pair.helper)
    if writer:
        result = cute.make_rmem_tensor((4,), BFloat16)
        for j in cutlass.range_constexpr(4):
            value = BFloat16(merged[j] / den)
            sigmoid = BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gates[j]))))
            result[j] = BFloat16(Float32(value) * Float32(sigmoid))
        dst = cute.local_tile(out, (4,), (col // 4,))
        if cutlass.const_expr(scale_out is None):
            cute.autovec_copy(result, dst)
        else:
            layer_quant.store_fp8(dst, result.load(), scale_out)
    # Another task on this CTA can reuse the partials before the next grid sync.
    sync()


@cute.jit
def attend(me: Local, q, keys, values, pos, gate, out, nq: cutlass.Constexpr,
           nkv: cutlass.Constexpr, tokens, window, draft: cutlass.Constexpr, db,
           sync: cutlass.Constexpr, scale_out=None, pair: KVPair | None = None):  # fmt: skip
    """Target counts the query in its window. Draft includes distance window on both sides."""
    # With split KV each CTA owns a task and all compute warps enter the
    # same barriers. Otherwise deal one task to each warp, CTA first.
    task, stride = cute.arch.block_idx()[0], cute.arch.grid_dim()[0]
    if cutlass.const_expr(db is None):
        task += me.warp * stride
        stride *= me.warps
    if cutlass.const_expr(pair is not None):
        task = pair.task
    group = nq // nkv
    tiles = (group + 7) // 8
    start = Int32(pos[0])
    g, c = me.lane // 4, me.lane % 4
    for i in cutlass.range(task, tokens * nkv * tiles, stride, unroll=1):
        t, kvh = i // (nkv * tiles), (i // tiles) % nkv
        head0 = kvh * group + (i % tiles) * 8
        stop = (kvh + 1) * group
        if cutlass.const_expr(draft):
            first, end = symmetric_window(start, t, tokens, window)
        else:
            position = start + t
            end = position + 1
            first = cutlass.max(Int32(0), window_first(position, window))

        if cutlass.const_expr(pair is not None):
            pair.prepare(me, sync)
        h = cutlass.min(head0 + g, stop - 1)
        query = [load_words16(q[t, None], h * HEAD_DIM + 32 * j + 8 * c) for j in range(4)]
        maximum = -Float32.inf
        denom = Float32(0)
        acc = [[Float32(0)] * 4 for _ in range(8)]
        if cutlass.const_expr(db is not None):
            first += me.warp * 16
        step = 16 if cutlass.const_expr(db is None) else 16 * COMPUTE_WARPS
        if cutlass.const_expr(pair is not None):
            # Alternate complete stripes so the owner always has the first visible key.
            first += cutlass.select_(pair.helper, step, 0)
            step = cutlass.select_(pair.enabled, 2 * step, step)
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
            ahead = cutlass.min(end - 1, base + cutlass.max(Int32(64), step) + me.lane // 2)
            col = kvh * HEAD_DIM + 64 * (me.lane % 2)
            for cache in (keys, values):
                cute.arch.prefetch((cache[ahead, None].iterator + col).llvm_ptr, cache_level="L2")
            probs, maximum, denom, scale = _probabilities(query, k, base, end, c, maximum, denom)
            acc = _accumulate(acc, v, probs, scale, c)

        if cutlass.const_expr(db is not None):
            _merge(
                me,
                db,
                sync,
                maximum,
                denom,
                acc,
                head0,
                stop,
                gate[t, None],
                out[t, None],
                scale_out,
                pair,
            )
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
