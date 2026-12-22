"""Glimmer attention inside the persistent layer's compute role.

Prepare normalizes Q in place and appends K/V; the caller publishes those writes
before attend reads them. A warp shares one KV stream across up to eight
query heads of a single token, so they have identical masks. Each step
computes Q Kᵀ (8 x 16, reducing 128) and Vᵀ Pᵀ (128 x 8, reducing 16) in registers.

A K or V cache is one BF16 tensor or a (codes, scales) pair of NVFP4 byte planes
(``megakernel.kv_cache``), which specializes the kernel. NVFP4 appends quantize the BF16 row
the BF16 kernel stores, and reads decode each row into the registers or tile the BF16 kernel
loads it into, so attention over NVFP4 rows equals BF16 attention over their exact values.
"""

from dataclasses import dataclass

import cutlass
from attn_gym.warpdrive import Local
from cutlass import BFloat16, Boolean, Float32, Int32, cute

from mega_decode.glimmer import layer_quant
from mega_decode.glimmer.layer_sync import COUNTER_STRIDE
from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.attention import (
    EMPTY_MAX,
    combine2,
    lane_scales,
    merge_partials,
    symmetric_window,
    window_first,
)
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS, HEAD_DIM, LOG2E
from mega_decode.megakernel.flash_tile import (
    CHUNKS,
    fetch_rows,
    query_words,
    ring_tiles,
    softmax_row,
    stage_rows,
    store_rows,
    tile_accumulate,
    tile_layout,
    tile_scores,
)
from mega_decode.megakernel.formats import KV_BLOCK
from mega_decode.megakernel.kv_quant import (
    code_words,
    fetch_nvfp4_rows,
    head_scales,
    nvfp4_kv_block,
    nvfp4_kv_values,
    prefetch_nvfp4_row,
    scale_byte,
    store_dequant_rows,
    store_nvfp4_block,
)
from mega_decode.megakernel.multi_gemv import mma_bf16, mma_unit, pv_words
from mega_decode.megakernel.regmath import (
    bf16_round,
    group_reduce,
    group_sum,
    load_frag,
    load_words16,
    sigmoid_gate_bf16,
    warp_inv_rms_from_squares,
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
    inv = warp_inv_rms_from_squares(squares, HEAD_DIM, eps)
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
    if cutlass.const_expr(dst is not None):
        for i in cutlass.range_constexpr(4):
            dst[base + 32 * i] = BFloat16(x[i])
    return x


def _nvfp4(cache) -> bool:
    """Whether a K or V cache is NVFP4 (codes, scales) planes rather than one BF16 tensor."""
    return isinstance(cache, tuple)


def _plane(cache):
    return cache[0] if _nvfp4(cache) else cache


def _rows(cache, slot):
    """One sequence of a batched K or V cache."""
    if _nvfp4(cache):
        return tuple(t[slot, None, None] for t in cache)
    return cache[slot, None, None]


def _head_planes(cache, kv):
    """KV head ``kv``'s (row, byte) views of NVFP4 (row, head x byte) planes."""
    views = []
    for t, width in zip(cache, (HEAD_DIM // 2, HEAD_DIM // KV_BLOCK), strict=True):
        rows = cute.make_layout((t.shape[0], width), stride=(t.layout.stride[0], 1))
        views.append(cute.make_tensor(t.iterator + kv * width, rows))
    return tuple(views)


@cute.jit
def depth(pos, row):
    if cutlass.const_expr(isinstance(pos, tuple)):
        return pos[1][row, 16]
    return row


@cute.jit
def _cache_row(row, origin, ancestor):
    # The low half-warp holds the query's path, indexed by logical depth. Map
    # only the tentative suffix, before loading either K or V. A sibling's NaN
    # must never enter the MMA, even in a lane whose probability will be zero.
    if cutlass.const_expr(ancestor is not None):
        node = cute.arch.shuffle_sync(ancestor, offset=(row - origin) & 15)
        return cutlass.select_(row < origin, row, origin + node)
    return row


@cute.jit
def _blocks(keys, pos, tokens):
    if cutlass.const_expr(isinstance(pos, tuple)):
        return Int32(pos[0][0]), tokens
    if cutlass.const_expr(cute.rank(_plane(keys)) == 3):
        return pos, tokens // _plane(keys).shape[0]
    return Int32(pos[0]), tokens


@cute.jit
def _history(keys, values, start, token, steps):
    """Map a flat row to its block start, local offset and private KV history."""
    if cutlass.const_expr(cute.rank(_plane(keys)) == 3):
        slot = token // steps
        return start[slot], token % steps, _rows(keys, slot), _rows(values, slot)
    return start, token, keys, values


@cute.jit
def _append_kv(me, k, v, keys, values, start, freq, weight, eps: cutlass.Constexpr,
               rope, token, head, rotation=None, steps=None, pos=None):  # fmt: skip
    origin, offset, kc, vc = _history(keys, values, start, token, steps)
    slot = origin + offset
    position = origin + depth(pos, offset)
    if cutlass.const_expr(_nvfp4(kc)):
        x = _norm_rope(k[token, None], None, head, me.lane, position, freq, weight, eps, 1.0, rope,
                       rotation)  # fmt: skip
        _append_nvfp4(me.lane, x, v[token, None], kc, vc, slot, head)
    else:
        _norm_rope(
            k[token, None],
            kc[slot, None],
            head,
            me.lane,
            position,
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
            cute.local_tile(vc[slot, None], (4,), (tile,)),
        )


@cute.jit
def _append_nvfp4(lane, x, v, kc, vc, slot, head):
    """Store row ``slot`` of NVFP4 K from ``_norm_rope``'s channels (lane l: l + 32 i of the
    head, so 16 lanes share a block) and of V from ``v`` (lane l: 4 l .. 4 l + 3, 4 lanes)."""
    base = head * HEAD_DIM
    for i in cutlass.range_constexpr(4):
        # The value the BF16 kernel stores: the rotation's sum is not rounded yet.
        words, byte = nvfp4_kv_block([bf16_round(x[i])], 16)
        if lane % 16 == 0:
            store_nvfp4_block(kc[0][slot, None], kc[1][slot, None], base + 32 * i + lane,
                              words, byte)  # fmt: skip
    frag = load_frag(v, base + 4 * lane, 4)
    words, byte = nvfp4_kv_block([Float32(frag[j]) for j in range(4)], 4)
    if lane % 4 == 0:
        store_nvfp4_block(vc[0][slot, None], vc[1][slot, None], base + 4 * lane, words, byte)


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
    """Append one consecutive block per sequence. All head axes are flattened."""
    warp = cute.arch.block_idx()[0] * me.warps + me.warp
    stride = cute.arch.grid_dim()[0] * me.warps
    start, steps = _blocks(keys, pos, tokens)
    for i in cutlass.range(warp, tokens * nq, stride, unroll=1):
        t = i // nq
        row = q[t, None]
        origin, offset, _, _ = _history(keys, values, start, t, steps)
        _norm_rope(
            row, row, i % nq, me.lane, origin + depth(pos, offset), freq, q_norm, eps, scale, rope
        )
    for i in cutlass.range(warp, tokens * nkv, stride, unroll=1):
        _append_kv(
            me,
            k,
            v,
            keys,
            values,
            start,
            freq,
            k_norm,
            eps,
            rope,
            i // nkv,
            i % nkv,
            steps=steps,
            pos=pos,
        )


@cute.jit
def _key_words(kc, row, kvh, c):
    """``attend``'s K words of a row: channels 32 j + 8 c of head ``kvh`` (NVFP4 blocks 2 j + c // 2)."""
    if cutlass.const_expr(not _nvfp4(kc)):
        key = kc[row, None]
        return [load_words16(key, kvh * HEAD_DIM + 32 * j + 8 * c) for j in range(4)]
    codes, scales = kc[0][row, None], head_scales(kc[1][row, None], kvh * HEAD_DIM)
    words = []
    for j in cutlass.range_constexpr(4):
        code = code_words(codes, kvh * HEAD_DIM + 32 * j + 8 * c, 1)[0]
        words.append(nvfp4_kv_values([code], scale_byte(scales[j // 2], 2 * (j % 2) + c // 2)))
    return words


@cute.jit
def _value_frags(vc, row, kvh, g):
    """``attend``'s V fragments of a row: 8 bf16 channels from 64 m + 8 g of head ``kvh`` (NVFP4
    blocks 4 m + g // 2)."""
    if cutlass.const_expr(not _nvfp4(vc)):
        value = vc[row, None]
        return [load_frag(value, kvh * HEAD_DIM + 64 * m + 8 * g, 8) for m in range(2)]
    codes, scales = vc[0][row, None], head_scales(vc[1][row, None], kvh * HEAD_DIM)
    frags = []
    for m in cutlass.range_constexpr(2):
        code = code_words(codes, kvh * HEAD_DIM + 64 * m + 8 * g, 1)[0]
        words = nvfp4_kv_values([code], scale_byte(scales[m], g // 2))
        frag = cute.make_rmem_tensor((4,), Int32)
        for j in cutlass.range_constexpr(4):
            frag[j] = words[j]
        frags.append(cute.recast_tensor(frag, BFloat16))
    return frags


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
def accumulate_pv(acc, values, probs, scale, c):
    """Rescale the online numerator for both heads before each channel pair's MMA."""
    scales = [cute.arch.shuffle_sync(scale, offset=4 * (2 * c + e)) for e in range(2)]
    for j in cutlass.range_constexpr(len(acc)):
        words = pv_words(lambda b, m, e, j=j: values[2 * b + e][m][j])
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
                merged, _peak, den = combine2(high, den, merged, buf[0, 1], buf[1, 1], vec)
        return den, merged


@cute.jit
def _gated_store(merged, den, gates, out, col, scale_out):
    """Normalize four channels from ``col``; only the target applies a sigmoid gate."""
    result = cute.make_rmem_tensor((4,), BFloat16)
    for j in cutlass.range_constexpr(4):
        # Keep the BF16 conversion next to the division, before the sigmoid.
        value = BFloat16(merged[j] / den)
        if cutlass.const_expr(gates is None):
            result[j] = value
        else:
            result[j] = sigmoid_gate_bf16(value, gates[j])
    dst = cute.local_tile(out, (4,), (col // 4,))
    if cutlass.const_expr(scale_out is None):
        cute.autovec_copy(result, dst)
    else:
        layer_quant.store_fp8(dst, result.load(), scale_out)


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
    gates = None if cutlass.const_expr(gate is None) else load_frag(gate, col, 4)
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
    merged, high, den = merge_partials(
        stats[0, h, None],
        stats[1, h, None],
        partial[None, me.lane, me.warp, None],
        COMPUTE_WARPS,
        maximum=cute.arch.fmax,
    )
    writer = head0 + h < stop
    if cutlass.const_expr(pair is not None):
        den, merged = pair.combine(me, sync, high, den, merged)
        writer = writer & (not pair.helper)
    if writer:
        _gated_store(merged, den, gates, out, col, scale_out)
    # Another task on this CTA can reuse the partials before the next grid sync.
    sync()


@cute.jit
def attend(me: Local, q, keys, values, pos, gate, out, nq: cutlass.Constexpr,
           nkv: cutlass.Constexpr, tokens, window, draft: cutlass.Constexpr, db,
           sync: cutlass.Constexpr, scale_out=None, pair: KVPair | None = None,
           single_task=None, head_major: cutlass.Constexpr = False):  # fmt: skip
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
    start, steps = _blocks(keys, pos, tokens)
    g, c = me.lane // 4, me.lane % 4
    limit = tokens * nkv * tiles
    if cutlass.const_expr(single_task is not None):
        # The mixed-length batch has already assigned this CTA one unsplit task.
        task, limit = single_task, single_task + 1
    for i in cutlass.range(task, limit, stride, unroll=1):
        if cutlass.const_expr(head_major):
            # Nearby CTAs reuse one KV head without changing any query's window or reduction.
            t, kvh = (i // tiles) % tokens, i // (tiles * tokens)
        else:
            t, kvh = i // (nkv * tiles), (i // tiles) % nkv
        head0 = kvh * group + (i % tiles) * 8
        stop = (kvh + 1) * group
        origin, offset, kc, vc = _history(keys, values, start, t, steps)
        if cutlass.const_expr(draft):
            first, end = symmetric_window(origin, offset, steps, window)
        else:
            position = origin + depth(pos, offset)
            end = position + 1
            first = cutlass.max(Int32(0), window_first(position, window))

        if cutlass.const_expr(isinstance(pos, tuple)):
            ancestor = pos[1][t, me.lane % 16]
        else:
            ancestor = None
        if cutlass.const_expr(pair is not None):
            pair.prepare(me, sync)
        h = cutlass.min(head0 + g, stop - 1)
        query = [load_words16(q[t, None], h * HEAD_DIM + 32 * j + 8 * c) for j in range(4)]
        maximum = Float32(EMPTY_MAX)
        denom = Float32(0)
        acc = [[Float32(0)] * 4 for _ in range(8)]
        if cutlass.const_expr(db is not None):
            first += me.warp * 16
        step = 16 if cutlass.const_expr(db is None) else 16 * COMPUTE_WARPS
        if cutlass.const_expr(pair is not None):
            # Alternate complete stripes. A positive window guarantees the pair has a key.
            first += cutlass.select_(pair.helper, step, 0)
            step = cutlass.select_(pair.enabled, 2 * step, step)
        for base in cutlass.range(first, end, step, unroll=1):
            # Clamp both operands to the last visible row: zero probability
            # would not neutralize a NaN in a rejected suffix of V.
            k, v = [], []
            for b in cutlass.range_constexpr(2):
                row = cutlass.min(base + 8 * b + g, end - 1)
                k.append(_key_words(kc, _cache_row(row, origin, ancestor), kvh, c))
                for e in cutlass.range_constexpr(2):
                    row = cutlass.min(base + 8 * b + 2 * c + e, end - 1)
                    v.append(_value_frags(vc, _cache_row(row, origin, ancestor), kvh, g))
            # Prefetch the next stripe, or four tiles ahead on the single-warp path.
            ahead = cutlass.min(end - 1, base + cutlass.max(Int32(64), step) + me.lane // 2)
            if cutlass.const_expr(_nvfp4(kc)):
                # A head's NVFP4 K or V row sits in one line: even lanes take K, odd V.
                if me.lane % 2 == 0:
                    prefetch_nvfp4_row(kc[0][ahead, None], kc[1][ahead, None], kvh * HEAD_DIM)
                else:
                    prefetch_nvfp4_row(vc[0][ahead, None], vc[1][ahead, None], kvh * HEAD_DIM)
            elif cutlass.const_expr(not head_major):
                col = kvh * HEAD_DIM + 64 * (me.lane % 2)
                for cache in (kc, vc):
                    cute.arch.prefetch(
                        (cache[ahead, None].iterator + col).llvm_ptr, cache_level="L2"
                    )
            probs, maximum, denom, scale = _probabilities(query, k, base, end, c, maximum, denom)
            acc = accumulate_pv(acc, v, probs, scale, c)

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
                None if cutlass.const_expr(draft) else gate[t, None],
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


# Split-KV verification. A unit is one KV head's GROUP query heads for UNIT_TOKENS
# consecutive tokens. Two warps share each token, each accumulating half the head dims,
# and each warp's MMA rows share a mask. Each split CTA streams one chunk of keys
# through KV_STAGES (K, V) tiles of SPLIT_TILE keys and publishes per-row log2 states;
# a warp per (token, head) merges them.
GROUP = 16
UNIT_TOKENS = COMPUTE_WARPS // 2
UNIT_DIMS = HEAD_DIM // 2
SPLIT_TILE = 32
KV_STAGES = 2
KV_STAGE_FLOATS = KV_STAGES * SPLIT_TILE * HEAD_DIM  # BF16 K and V tiles of every stage.
MAX_SPLITS = 32  # One lane holds each split's state in the merge.
MERGE_BATCH = 4  # Split rows in flight per merging lane.
PARTIAL_ROW = HEAD_DIM + 4  # Numerator, max, denominator; 16-byte aligned rows.
PARTIAL_FLOATS = UNIT_TOKENS * GROUP * PARTIAL_ROW  # One split CTA's partials.


@cute.jit
def unit_keys(start, part, window):
    """Keys ``[lo, hi)`` visible to any token of the unit's part of the block."""
    first_token = start + UNIT_TOKENS * part
    lo = cutlass.max(Int32(0), window_first(first_token, window))
    return lo, first_token + UNIT_TOKENS


@cute.jit
def split_count(start, window, parts: cutlass.Constexpr, limit: cutlass.Constexpr):
    """Splits per unit: one per key tile of the widest unit, at most ``limit``."""
    lo, hi = unit_keys(start, parts - 1, window)
    return cutlass.min(Int32(limit), (hi - lo + SPLIT_TILE - 1) // SPLIT_TILE)


@cute.jit
def _split_width(lo, hi, splits):
    """Keys per split: whole tiles, enough for ``splits`` to cover ``[lo, hi)``."""
    return ((hi - lo + SPLIT_TILE - 1) // SPLIT_TILE + splits - 1) // splits * SPLIT_TILE


@cute.jit
def split_keys(start, part, window, split, splits):
    """Whole tiles of the unit's keys for ``split``; trailing splits may be empty."""
    lo, hi = unit_keys(start, part, window)
    per = _split_width(lo, hi, splits)
    first = cutlass.min(lo + split * per, hi)
    return first, cutlass.min(first + per, hi)


@cute.jit
def tree_split_keys(start, window, split, splits):
    """Logical keys ``[first, end)`` of ``split`` for all 16 nodes of a tree: the committed prefix,
    then one key per depth.

    One range serves every node, so its width follows ``split_keys`` for depths 0..3. A deeper
    node of a chain gets the same splits unless its part of the block needs one more tile per
    split. Here the last split takes that extra tile.
    """
    lo, hi = unit_keys(start, 0, window)
    per = _split_width(lo, hi, splits)
    hi = start + 16
    first = cutlass.min(lo + split * per, hi)
    return first, cutlass.select_(split == splits - 1, hi, cutlass.min(first + per, hi))


@cute.jit
def _stage_tile(kc, vc, ring, layout, first, end, tile, tid):
    # One commit group per tile, empty past the chunk, so waits count tiles.
    elems = cute.cosize(layout)
    slot = (ring + (tile % KV_STAGES) * 2 * elems).align(16)
    kb = first + tile * SPLIT_TILE
    if kb < end:
        dst = cute.make_tensor(slot, layout)
        # compile_layer declares the 16-byte base alignment TVM-FFI checks at each launch.
        # Both head and row offsets are multiples of 128 BF16.
        stage_rows(kc, dst, kb, end, tid, COMPUTE_THREADS, aligned=True)
        dst = cute.make_tensor((slot + elems).align(16), layout)
        stage_rows(vc, dst, kb, end, tid, COMPUTE_THREADS, aligned=True)
    cute.arch.cp_async_commit_group()


@cute.jit
def _fetch(cache, first, end, frag, tid):
    if cutlass.const_expr(_nvfp4(cache)):
        fetch_nvfp4_rows(*cache, first, end, frag, tid, COMPUTE_THREADS)
    else:
        fetch_rows(cache, first, end, frag, tid, COMPUTE_THREADS)


@cute.jit
def _store_fragment(frag, tile, tid):
    if cutlass.const_expr(frag.element_type == Int32):
        store_dequant_rows(frag, tile, tid, COMPUTE_THREADS)
    else:
        store_rows(frag, tile, tid, COMPUTE_THREADS)


@cute.jit
def _fold_scores(scores, kb, c, visible, position, maximum, total, out):
    """Mask the tile of keys from ``kb``, fold it into the statistics and return its probabilities."""
    probs = cute.make_rmem_tensor((SPLIT_TILE // 16, 4), Int32)
    for h in cutlass.range_constexpr(2):
        logits = cute.make_rmem_tensor((2, SPLIT_TILE // 8), Float32)
        for n in cutlass.range_constexpr(SPLIT_TILE // 8):
            for j in cutlass.range_constexpr(2):
                key = kb + 8 * n + 2 * c + j
                x = scores[n][2 * h + j] * (LOG2E * HEAD_DIM**-0.5)
                logits[j, n] = x if (key >= visible) & (key <= position) else -Float32.inf
        softmax_row(logits, h, maximum, total, out, probs)
    return probs


@cute.jit
def attend_split(me: Local, q, keys, values, start, window, kv, part, first, end, smem,
                 partial, sync: cutlass.Constexpr, registers: cutlass.Constexpr = False,
                 causal_v: cutlass.Constexpr = False, paths=None):  # fmt: skip
    """Publish this CTA's partial states of keys ``[first, end)`` into ``partial``.

    ``partial`` is (PARTIAL_ROW, GROUP, UNIT_TOKENS) FP32. ``smem`` holds
    KV_STAGE_FLOATS. Every compute warp enters; an empty chunk publishes empty states.
    ``registers`` stages BF16 through registers instead of cp.async, as NVFP4 always does.

    With a tree's ``paths`` (``DraftSelector.tree``), keys count along a query's own history
    (``tree_split_keys``): the committed prefix, then its ancestors by depth, wherever their rows
    lie in the block. The four queries share the prefix tiles as in a chain. The tiles from the
    block's first key on stage every node's row, and each lane looks up the rows of its own
    query's keys there. BF16 through cp.async only.
    """
    g, c = me.lane // 4, me.lane % 4
    local, dims = me.warp % UNIT_TOKENS, me.warp // UNIT_TOKENS * UNIT_DIMS
    token = UNIT_TOKENS * part + local
    if cutlass.const_expr(paths is None):
        position = start + token
    else:
        position = start + paths[token, 16]
    visible = cutlass.max(Int32(0), window_first(position, window))
    row = q[token, None]
    head = kv * GROUP + g
    # Q stays in registers across tiles: each warp accumulates only UNIT_DIMS outputs.
    qa = query_words(
        cute.local_tile(row, (HEAD_DIM,), (head,)),
        cute.local_tile(row, (HEAD_DIM,), (head + 8,)),
        me.lane,
    )
    layout = tile_layout(SPLIT_TILE)
    ring = cute.recast_ptr(smem.iterator, dtype=BFloat16)
    tile_elems = cute.cosize(layout)
    nvfp4 = _nvfp4(keys)
    if cutlass.const_expr(nvfp4):
        kc, vc = _head_planes(keys, kv), _head_planes(values, kv)
    else:
        rows = cute.make_layout((keys.shape[0], HEAD_DIM), stride=(keys.layout.stride[0], 1))
        kc = cute.make_tensor(keys.iterator + kv * HEAD_DIM, rows)
        vc = cute.make_tensor(values.iterator + kv * HEAD_DIM, rows)
    # A batch can run short tasks alongside long splits. Use registers for both
    # formats to avoid cp.async's cost on untaken paths (megakernel/AGENTS.md).
    staged_in_regs = nvfp4 or registers
    if cutlass.const_expr(staged_in_regs):
        copies = SPLIT_TILE * CHUNKS // COMPUTE_THREADS
        if cutlass.const_expr(nvfp4):
            shape, dtype = (copies, 2), Int32
        else:
            # Keep each fetched BF16x8 together until its vector store. An
            # interleaved register fragment spills on SM100 at 32 rows.
            shape, dtype = cute.make_ordered_layout((copies, 8), order=(1, 0)), BFloat16
        kf = cute.make_rmem_tensor(shape, dtype)
        vf = cute.make_rmem_tensor(shape, dtype)

    maximum = cute.make_rmem_tensor((2,), Float32)
    total = cute.make_rmem_tensor((2,), Float32)
    out = cute.make_rmem_tensor((UNIT_DIMS // 8, 4), Float32)
    maximum.fill(EMPTY_MAX)
    total.fill(0.0)
    out.fill(0.0)
    if cutlass.const_expr(paths is not None):
        # The loop below takes the tiles that hold only committed keys.
        assert not (staged_in_regs or causal_v)
        last = end
        prefix = cutlass.max(cutlass.min(end, start) - first, Int32(0))
        end = first + prefix // SPLIT_TILE * SPLIT_TILE
    tiles = (end - first + SPLIT_TILE - 1) // SPLIT_TILE
    if cutlass.const_expr(staged_in_regs):  # noqa: SIM102
        # Stage tile 0 up front. Then iteration i stages tile i + 1, keeping
        # only one plane's registers at a time.
        if first < end:
            k_next, v_next = ring_tiles(ring, layout, 0, KV_STAGES)
            for cache, frag, tile in ((kc, kf, k_next), (vc, vf, v_next)):
                _fetch(cache, first, end, frag, me.tid)
                _store_fragment(frag, tile, me.tid)
    # Iteration i stages tile i and scores tile i - KV_STAGES + 1, from one call site.
    for i in cutlass.range(0 if staged_in_regs else -(KV_STAGES - 1), tiles, unroll=1):
        if i >= 0:
            if cutlass.const_expr(not staged_in_regs):
                cute.arch.cp_async_wait_group(KV_STAGES - 2)
            # Publishes tile i and retires every reader of the slot tile i + 1 reuses.
            sync()
        if cutlass.const_expr(staged_in_regs):
            staged = first + (i + 1) * SPLIT_TILE
            if staged < end:
                _fetch(kc, staged, end, kf, me.tid)
                # BF16 planes spill across the score and value MMAs with 160
                # compute registers. Stage both before the score instead.
                if cutlass.const_expr(not nvfp4):
                    k_next, v_next = ring_tiles(ring, layout, i + 1, KV_STAGES)
                    _store_fragment(kf, k_next, me.tid)
                    _fetch(vc, staged, end, vf, me.tid)
                    _store_fragment(vf, v_next, me.tid)
        else:
            _stage_tile(kc, vc, ring, layout, first, end, i + KV_STAGES - 1, me.tid)
        if i >= 0:
            slot = (ring + (i % KV_STAGES) * 2 * tile_elems).align(16)
            kb = first + i * SPLIT_TILE
            scores = tile_scores(qa, cute.make_tensor(slot, layout), me.lane)
            if cutlass.const_expr(nvfp4):
                # Smaller NVFP4 planes overlap K with scoring and V with accumulation.
                k_next, v_next = ring_tiles(ring, layout, i + 1, KV_STAGES)
                if staged < end:
                    _store_fragment(kf, k_next, me.tid)
                    _fetch(vc, staged, end, vf, me.tid)
            probs = _fold_scores(scores, kb, c, visible, position, maximum, total, out)
            values_tile = cute.make_tensor((slot + tile_elems).align(16), layout)
            if cutlass.const_expr(causal_v):
                # The four queries share a tile but not a causal boundary. A
                # masked probability of zero cannot suppress a future NaN.
                if kb <= position:
                    tile_accumulate(probs, values_tile, out, me.lane, dims, position - kb)
            else:
                tile_accumulate(probs, values_tile, out, me.lane, dims)
            if cutlass.const_expr(nvfp4):  # noqa: SIM102
                if staged < end:
                    _store_fragment(vf, v_next, me.tid)
    # The next user of this shared memory may write it once every warp is done.
    if cutlass.const_expr(not staged_in_regs):
        cute.arch.cp_async_wait_group(0)
    sync()
    if cutlass.const_expr(paths is not None):  # noqa: SIM102
        if end < last:
            # The ring holds the block's 16 rows and the up to 31 before them in their tile.
            staged = cutlass.min(end, start)
            # Loaded here because the loop above has no register to carry it: spills there
            # cost a GB300 step 0.7 ms at 128K keys.
            ancestor = paths[token, me.lane % 16]
            for j in cutlass.range_constexpr(KV_STAGES):
                _stage_tile(kc, vc, ring, layout, staged, start + 16, j, me.tid)
            cute.arch.cp_async_wait_group(0)
            sync()
            ring_rows = cute.make_layout(
                (8, CHUNKS, (SPLIT_TILE, KV_STAGES)), stride=(1, 8, (HEAD_DIM, 2 * tile_elems))
            )
            keys_ring = cute.make_tensor(ring.align(16), ring_rows)
            values_ring = cute.make_tensor((ring + tile_elems).align(16), ring_rows)
            for kb in cutlass.range(end, last, SPLIT_TILE, unroll=1):
                tile_rows = []
                for n in cutlass.range_constexpr(SPLIT_TILE // 16):
                    # Past its own depth a query's path repeats the root, never a sibling:
                    # zero probabilities would not hide a sibling's NaN.
                    key = kb + 16 * n + me.lane % 16
                    tile_rows.append(_cache_row(key, start, ancestor) - staged)
                scores = tile_scores(qa, keys_ring, me.lane, tile_rows)
                probs = _fold_scores(scores, kb, c, visible, position, maximum, total, out)
                tile_accumulate(probs, values_ring, out, me.lane, dims, rows=tile_rows)
            sync()
    for h in cutlass.range_constexpr(2):
        dst = partial[None, g + 8 * h, local]
        for n in cutlass.range_constexpr(UNIT_DIMS // 8):
            pair = cute.make_rmem_tensor((2,), Float32)
            pair[0], pair[1] = out[n, 2 * h], out[n, 2 * h + 1]
            cute.autovec_copy(pair, cute.local_tile(dst, (2,), ((dims + 8 * n) // 2 + c,)))
        if (c == 0) & (dims == 0):
            dst[HEAD_DIM], dst[HEAD_DIM + 1] = maximum[h], total[h]


@cute.jit
def prefetch_split(keys, values, kv, first, end, tid):
    """Warm the split's committed NVFP4 rows in L2, two threads per K/V pair.

    Dropping this walk sped up the isolated layer but cost 65 and 210 us per
    16-token step on GB300 at 32K and 120K keys, respectively.
    """
    for row in cutlass.range(first + tid // 2, end, COMPUTE_THREADS // 2, unroll=1):
        if tid % 2 == 0:
            prefetch_nvfp4_row(keys[0][row, None], keys[1][row, None], kv * HEAD_DIM)
        else:
            prefetch_nvfp4_row(values[0][row, None], values[1][row, None], kv * HEAD_DIM)


@cute.jit
def merge_splits(lane, partials, splits, token, head, gate, out, scale_out):
    """Merge one (token, head) row's split states in a warp, then gate and store it.

    ``partials[None, head % GROUP, token % UNIT_TOKENS, split]`` is a split's row.
    """
    rows = partials[None, head % GROUP, token % UNIT_TOKENS, None]
    col = head * HEAD_DIM + 4 * lane
    mine = rows[None, cutlass.min(lane, splits - 1)]
    m = cutlass.select_(lane < splits, mine[HEAD_DIM], Float32(EMPTY_MAX))
    den = cutlass.select_(lane < splits, mine[HEAD_DIM + 1], Float32(0))
    gates = load_frag(gate, col, 4)
    scale, den = lane_scales(m, den)
    merged = cute.make_rmem_tensor((4,), Float32)
    merged.fill(0.0)
    for s0 in cutlass.range(0, splits, MERGE_BATCH, unroll=1):
        # Issue a batch of loads, clamped to the last split, before their first use.
        vecs = [load_frag(rows[None, cutlass.min(s0 + j, splits - 1)], 4 * lane, 4)
                for j in range(MERGE_BATCH)]  # fmt: skip
        for j in cutlass.range_constexpr(MERGE_BATCH):
            weight = cute.arch.shuffle_sync(scale, offset=(s0 + j) % 32)
            weight = cutlass.select_(s0 + j < splits, weight, Float32(0))
            for e in cutlass.range_constexpr(4):
                merged[e] = merged[e] + vecs[j][e] * weight
    _gated_store(merged, den, gates, out, col, scale_out)
