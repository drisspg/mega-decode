"""Grid barriers of a cooperative launch's compute warps, excluding the weight producer.

The single-counter barrier uses CUDA's cooperative_groups/details/sync.h scheme with
named barriers in place of whole-block barriers. Each CTA adds one except CTA 0,
which makes the increments sum to 2**31. Only the last arrival flips the sign bit
and clears the count. It can't flip again until every CTA has seen the change and
arrived at the next barrier, even across graph replays. The fixed B200 grids instead use
groups of eight CTAs to spread arrivals across cache lines.
"""

import cutlass
from attn_gym.warpdrive import NamedBarrier
from cutlass import Int32, Uint32, cute


@cute.jit
def grid_sync(state: cute.Tensor, sync: NamedBarrier, tid: Int32) -> None:
    """Order generic global accesses by all compute threads of a cooperative 1-D grid.

    Every CTA's compute role must call in lockstep phase order, including idle CTAs.
    ``sync`` covers exactly those threads and ``tid`` is their local index. Initialize
    ``state`` (one int32) to zero once and reuse only across stream-ordered launches.
    """
    sync.sync()
    if tid == 0:
        others = cute.arch.grid_dim()[0] - 1
        first = Int32(Uint32(1 << 31) - Uint32(others))
        increment = cutlass.select_(cute.arch.block_idx()[0] == 0, first, Int32(1))
        # Each arrival extends every earlier arrival's GPU release sequence. Acquiring
        # the flipped phase joins all of them before the second compute barrier.
        old = cute.arch.atomic_add(state.iterator, increment, sem="release", scope="gpu")
        current = old
        while (current ^ old) >= 0:
            current = cute.arch.load(state.iterator, Int32, sem="acquire", scope="gpu")
    sync.sync()


# One release counter per group of eight CTAs. Pad counters to separate cache lines.
COHORT_SIZE = 8
COUNTER_STRIDE = 32


@cute.jit
def arrive_group(counters, tid, ctas: cutlass.Constexpr = 0):
    """One lane publishes this CTA's writes, returning the next whole-group count."""
    prior = Int32(0)
    if tid == 0:
        group = cute.arch.block_idx()[0] // COHORT_SIZE
        increment = Int32(1)
        if cutlass.const_expr(ctas % COHORT_SIZE):
            # A half-full final cohort must reach the same boundary as the rest.
            assert ctas % COHORT_SIZE == COHORT_SIZE // 2
            increment = cutlass.select_(group == ctas // COHORT_SIZE, Int32(2), Int32(1))
        prior = cute.arch.atomic_add(
            counters + group * COUNTER_STRIDE, increment, sem="release", scope="gpu"
        )
    prior = cute.arch.shuffle_sync(prior, offset=0)
    return (Uint32(prior) & Uint32(2**32 - COHORT_SIZE)) + Uint32(COHORT_SIZE)


def writer_groups(writers: int) -> int:
    groups = (writers + COHORT_SIZE - 1) // COHORT_SIZE
    assert 1 <= groups <= 32
    return groups


@cute.jit
def _pending(ptr, boundary):
    arrived = cute.arch.load(ptr, Int32, sem="acquire", scope="gpu")
    # Subtract modulo 2**32 before interpreting the distance as signed.
    return Int32(Uint32(arrived) - boundary) < 0


@cute.jit
def wait_for_group(ptr, boundary):
    pending = _pending(ptr, boundary)
    while pending:
        pending = _pending(ptr, boundary)


@cute.jit
def join_groups(ptr, lane, writers: cutlass.Constexpr, readers: cutlass.Constexpr):
    """Join leading writer cohorts in one warp per CTA of a cooperative grid.

    Every CTA arrives, including non-writers, so each local prior count gives
    the same next multiple of eight even across stream-ordered replays and
    uint32 wrap. Reader CTAs acquire every writer cohort's release sequence.
    Partial cohorts wait for the remaining CTAs too. Give independent edges
    separate counters: unlike a full grid join, non-readers can run ahead.
    """
    groups = writer_groups(writers)
    goal = arrive_group(ptr, lane)
    if cute.arch.block_idx()[0] < readers:
        # Keep control uniform even on the last iteration before the TMA issue.
        src = ptr + lane % groups * COUNTER_STRIDE
        pending = _pending(src, goal)
        while cute.arch.vote_any_sync(pending):
            pending = _pending(src, goal)
        cute.arch.sync_warp()
