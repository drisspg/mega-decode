"""Flash-decoding helpers for KV split assignment, head slices and online-softmax merges.

In ``head_vec`` and ``stage_row``, lane group ``lane // 8`` holds a position and lane
``j = lane % 8`` its dims ``8j .. 8j + 7`` and their rotate-half partners
``64 + 8j .. 64 + 8j + 7``.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from .constants import BLOCK
from .regmath import group_reduce, group_sum, load_vec

# Empty partials have zero numerator and denominator. Their max must be finite so
# even an all-empty merge has defined scales (exp2(EMPTY_MAX - EMPTY_MAX) = 1).
EMPTY_MAX = -1e30


@cute.jit
def window_first(pos, window):
    """Unclamped lower bound of a causal window counting the query at ``pos``."""
    return pos + 1 - window


@cute.jit
def window_before(pos, window):
    """First of up to ``window`` cached positions strictly before ``pos``."""
    return cutlass.max(Int32(0), pos - window)


@cute.jit
def symmetric_window(start, token, tokens, window):
    """Visible range including distance ``window`` either side of the block's query token."""
    pos = start + token
    return window_before(pos, window), cutlass.min(start + tokens, pos + window + 1)


@cute.jit
def split_span(pos, splits: cutlass.Constexpr, window: cutlass.Constexpr = None):
    """First cached block, block count and blocks per split for keys before ``pos``."""
    first = 0
    if cutlass.const_expr(window is not None):
        first = cutlass.max(window_first(pos, window), Int32(0)) // BLOCK
    n = (pos + BLOCK - 1) // BLOCK - first
    return first, n, cutlass.max((n + splits - 1) // splits, Int32(1))


@cute.jit
def split_blocks(
    pos, split, splits: cutlass.Constexpr, window: cutlass.Constexpr = None,
    new_keys_in_empty_split: cutlass.Constexpr = False,
):  # fmt: skip
    """Cached blocks ``[blk0, blk1)`` read by ``split``, and the split scoring new keys.

    Normally the last reader scores them (split 0 for an empty cache). With
    ``new_keys_in_empty_split`` the first idle split takes them if one exists.
    """
    first, n, per = split_span(pos, splits, window)
    blk0 = first + split * per
    blk1 = cutlass.max(cutlass.min(blk0 + per, first + n), blk0)
    if cutlass.const_expr(new_keys_in_empty_split):
        newest = cutlass.min((n + per - 1) // per, Int32(splits - 1))
    else:
        newest = cutlass.max(n - 1, Int32(0)) // per
    return blk0, blk1, newest


@cute.jit
def split_of_block(pos, splits: cutlass.Constexpr, window: cutlass.Constexpr = None):
    """Reader of the partially cached block containing ``pos`` (when not block-aligned).

    This need not be the split that scores the new keys.
    """
    first, _n, per = split_span(pos, splits, window)
    return (pos // BLOCK - first) // per


@cute.jit
def head_vec(src, base, d0):
    """This lane's dims d0..d0+7 and 64+d0..64+d0+7 of a head starting at ``base``."""
    lo = load_vec(src, base + d0, 8)
    hi = load_vec(src, base + 64 + d0, 8)
    out = cute.make_rmem_tensor((16,), Float32)
    for e in cutlass.range_constexpr(8):
        out[e] = lo[e]
        out[8 + e] = hi[e]
    return out


@cute.jit
def stage_row(stage, t, d0):
    """Dims d0..d0+7 and 64+d0..64+d0+7 of position ``t`` of a KV stage, as fp32."""
    out = cute.make_rmem_tensor((16,), Float32)
    for half in cutlass.range_constexpr(2):
        frag = cute.make_rmem_tensor((1, 8), BFloat16)
        cute.autovec_copy(cute.local_tile(stage, (1, 8), (t, d0 // 8 + 8 * half)), frag)
        vals = frag.load().to(Float32)
        for e in cutlass.range_constexpr(8):
            out[8 * half + e] = vals[0, e]
    return out


@cute.jit
def combine2(m, den, num, other_m, other_den, other_num: cute.Tensor):
    """Merge two log2 softmax states without normalizing either one."""
    peak = cute.arch.fmax(m, other_m)
    a, b = cute.math.exp2(m - peak), cute.math.exp2(other_m - peak)
    den = a * den + b * other_den
    merged = [a * num[j] + b * other_num[j] for j in range(len(num))]
    return merged, peak, den


@cute.jit
def merge_partials(
    maxes: cute.Tensor | Float32,
    dens: cute.Tensor | Float32,
    nums: cute.Tensor | None,
    count: cutlass.Constexpr,
    *,
    include_last=True,
    sink=None,
    maximum: cutlass.Constexpr = cutlass.max,
):
    """Merge log2 states in split order into ``(numerator, max, denominator)``.

    ``nums[channel, split]`` holds unnormalized outputs. Without it, each lane
    supplies one split's max and sum; return scales so the caller can stream the
    outputs. A missing last split is never read. An empty one contributes zero,
    even to an entirely empty group, which can be merged again but not normalized.
    ``maximum`` preserves the caller's NaN policy (cutlass.max or cute.arch.fmax).
    """
    if cutlass.const_expr(nums is None):
        peaks = cute.make_rmem_tensor((count,), Float32)
        result = peaks
    else:
        peaks = maxes
        result = [Float32(0.0)] * nums.shape[0]
    present = [True] * (count - 1) + [include_last]
    peak = Float32(EMPTY_MAX) if cutlass.const_expr(sink is None) else sink
    for s in cutlass.range_constexpr(count):
        if present[s]:
            if cutlass.const_expr(nums is None):
                peaks[s] = cute.arch.shuffle_sync(maxes, offset=s)
            peak = maximum(peak, peaks[s])
    den = Float32(0) if cutlass.const_expr(sink is None) else cute.math.exp2(sink - peak)
    for s in cutlass.range_constexpr(count):
        if present[s]:
            scale = cute.math.exp2(peaks[s] - peak)
            if cutlass.const_expr(nums is None):
                result[s] = scale
                weight = cute.arch.shuffle_sync(dens, offset=s)
            else:
                vec = cute.make_rmem_tensor((nums.shape[0],), Float32)
                cute.autovec_copy(nums[None, s], vec)
                for j in cutlass.range_constexpr(nums.shape[0]):
                    result[j] = result[j] + vec[j] * scale
                weight = dens[s]
            den += weight * scale
    return result, peak, den


@cute.jit
def split_scales(ml: cute.Tensor, splits: cutlass.Constexpr, sink=None):
    """Return the split scales and merged denominator from the warp's partial stats.

    Lane ``s`` holds split ``s``'s max (log2 units) and sum in ``ml[0:2]`` for
    ``s < splits <= 32``. The optional sink logit (also in log2 units) contributes
    to the maximum and seeds the denominator before accumulating in split order.
    """
    scales, _peak, den = merge_partials(ml[0], ml[1], None, splits, sink=sink)
    return scales, den


@cute.jit
def lane_scales(maximum, denominator):
    """Merge one split's log2 state per lane of a warp, for a runtime split count.

    Idle lanes pass ``EMPTY_MAX`` and zero. Return this lane's split scale, to stream
    its numerator with, and the merged denominator, summed as a butterfly.
    """
    peak = group_reduce(cute.arch.fmax, maximum, 32)
    scale = cute.math.exp2(maximum - peak)
    return scale, group_sum(denominator * scale, 32)
