"""Glimmer's layer-local BF16 RMSNorm and residuals, inside the compute role.

One CTA owns a token. Thread i owns columns i + 256*j throughout, so a following
normalize can read its own residual stores without a grid or block barrier. Only the
FP32 sum of squares crosses threads, through the projection's shared DB and barrier.
"""

import cutlass
from attn_gym.warpdrive import Local, NamedBarrier
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.megakernel.constants import COMPUTE_THREADS
from mega_decode.megakernel.regmath import cta_sum, fp32_reciprocal, red_layout


@cute.jit
def stripe(row: cute.Tensor, me: Local) -> cute.Tensor:
    assert cute.size(row) % COMPUTE_THREADS == 0
    return cute.local_partition(row, cute.make_layout(COMPUTE_THREADS), me.tid)


@cute.jit
def weighted(
    values: cute.Tensor,
    weight: cute.Tensor,
    eps: cutlass.Constexpr,
    centered: cutlass.Constexpr,
    db: cute.Tensor,
    sync: NamedBarrier,
    me: Local,
    slot: cutlass.Constexpr = None,
) -> cute.TensorSSA:
    """RMSNorm of a thread's stripe. An explicit slot is reserved by the caller."""
    x = values.load().to(Float32)
    squares = (x * x).reduce(cute.ReductionOp.ADD, Float32(0), 1)
    red = cute.make_tensor(db.iterator, red_layout(2))
    if cutlass.const_expr(slot is None):
        sync.sync()  # Like multi_gemv.finish, wait for the previous readers of DB.
    total = cta_sum(red, sync, (squares,), 0 if slot is None else slot, me.warp, me.lane)[0]
    width = cute.size(values) * COMPUTE_THREADS
    inv = cute.math.rsqrt(total * fp32_reciprocal(width) + Float32(eps))
    w = weight.load().to(Float32)
    if cutlass.const_expr(centered):
        result = (x * inv) * (1.0 + w)
    else:
        # The assistant rounds the unweighted norm before applying its scale.
        result = (x * inv).to(BFloat16).to(Float32) * w
    return result.to(BFloat16)


@cute.jit
def normalize(
    x: cute.Tensor,
    y: cute.Tensor,
    weight: cute.Tensor,
    eps: cutlass.Constexpr,
    centered: cutlass.Constexpr,
    token: Int32,
    db: cute.Tensor,
    sync: NamedBarrier,
    me: Local,
):
    """Write the normalized input to attention or the MLP, leaving x unchanged."""
    values = weighted(stripe(x[token, None], me), stripe(weight, me), eps, centered, db, sync, me)
    stripe(y[token, None], me).store(values)


@cute.jit
def residual(
    x: cute.Tensor,
    projection: cute.Tensor,
    post_weight: cute.Tensor | None,
    post_eps: cutlass.Constexpr,
    centered: cutlass.Constexpr,
    token: Int32,
    db: cute.Tensor,
    sync: NamedBarrier,
    me: Local,
):
    """Add the BF16 projection to x in place, post-normalizing only on the target."""
    row = projection[token, None]
    if cutlass.const_expr(centered):
        update = weighted(stripe(row, me), stripe(post_weight, me), post_eps, True, db, sync, me)
    else:
        update = stripe(row, me).load()
    dst = stripe(x[token, None], me)
    dst.store((dst.load().to(Float32) + update.to(Float32)).to(BFloat16))
