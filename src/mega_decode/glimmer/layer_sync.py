"""Grid barrier for a Glimmer layer's compute warps, excluding its weight producer.

Use the phase counter from CUDA's cooperative_groups/details/sync.h with Warpdrive
named barriers in place of whole-block barriers. Each CTA adds one except CTA 0,
which makes the increments sum to 2**31. Only the last arrival flips the sign bit
and clears the count. It can't flip again until every CTA has seen the change and
arrived at the next barrier, even across graph replays.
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
