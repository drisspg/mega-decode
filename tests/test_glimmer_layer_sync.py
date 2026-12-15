"""Every compute lane exchanges data with another CTA through reused global scratch."""

from dataclasses import dataclass

import cutlass
import pytest
import torch
from attn_gym.warpdrive import Local, NamedBarrier, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from cutlass import Int32, cute

from mega_decode.glimmer.layer_sync import COHORT_SIZE, COUNTER_STRIDE, grid_sync, join_groups
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from mega_decode.megakernel.launch import device_gpu_arch

CTAS = 48
ROUNDS = 17


@cute.jit
def cohort_sync(state, sync, tid):
    sync.sync()
    if tid < 32:
        join_groups(state.iterator, tid, CTAS, CTAS)
    sync.sync()


@dataclass(frozen=True)
class Exchange:
    state: cute.Tensor
    src: cute.Tensor
    scratch: cute.Tensor
    out: cute.Tensor


class GridSyncProbe(WarpSpecialized):
    def __init__(self, grouped):
        self.join = cohort_sync if grouped else grid_sync
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def producer(self, p: Exchange):
        pass  # The ninth warp never joins the grid barrier.

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: Exchange, *, me: Local):
        cta = cute.arch.block_idx()[0]
        value = p.src[cta, me.tid]
        for i in cutlass.range(ROUNDS, unroll=1):
            p.scratch[cta, me.tid] = value + i
            self.join(p.state, self.sync, me.tid)
            p.out[i, cta, me.tid] = p.scratch[(cta + 1) % CTAS, me.tid]
            # Guard reuse, but leave an odd number of barriers so each launch
            # starts with the opposite phase from the previous one.
            if i + 1 < ROUNDS:
                self.join(p.state, self.sync, me.tid)

    @cute.kernel
    def kernel(self, state, src, scratch, out):
        self.begin_roles()
        self.run_roles(Exchange(state, src, scratch, out))

    @cute.jit
    def __call__(self, state, src, scratch, out, stream):
        self.kernel.set_name_prefix("glimmer_grid_sync_probe")
        self.kernel(state, src, scratch, out).launch(
            **self.launch_config(grid=(CTAS, 1, 1)), cooperative=True, stream=stream
        )


def compile_probe(gpu_arch: str, words: int = 1):
    return compile_tvm_ffi(
        GridSyncProbe(words > 1),
        make_fake_compact_tensor(Int32, (words,)),
        make_fake_compact_tensor(Int32, (CTAS, COMPUTE_THREADS)),
        make_fake_compact_tensor(Int32, (CTAS, COMPUTE_THREADS)),
        make_fake_compact_tensor(Int32, (ROUNDS, CTAS, COMPUTE_THREADS)),
        name="glimmer_grid_sync_probe",
        gpu_arch=gpu_arch,
    )


@pytest.mark.parametrize("grouped", [False, True])
def test_grid_sync_scratch_reuse_and_replay(requires_cuda, grouped):
    if torch.cuda.get_device_capability() not in ((10, 0), (12, 1)):
        pytest.skip("Glimmer requires SM100 or SM121")
    words = CTAS // COHORT_SIZE * COUNTER_STRIDE if grouped else 1
    kernel = compile_probe(device_gpu_arch("cuda"), words)
    state = torch.zeros(words, device="cuda", dtype=torch.int32)
    if grouped:
        # Exercise wraparound while the two sides of a phase are polling.
        state[::COUNTER_STRIDE] = -3 * COHORT_SIZE
    src = torch.arange(CTAS * COMPUTE_THREADS, device="cuda", dtype=torch.int32).view(CTAS, -1)
    scratch = torch.empty_like(src)
    out = src.new_empty((ROUNDS, *src.shape))
    steps = torch.arange(ROUNDS, device="cuda", dtype=torch.int32)[:, None, None]
    kernel(state, src, scratch, out)
    torch.testing.assert_close(out, src.roll(-1, 0) + steps)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(state, src, scratch, out)
    for _ in range(4):
        src.add_(ROUNDS)
        graph.replay()
        torch.testing.assert_close(out, src.roll(-1, 0) + steps)
    if grouped:
        assert (state[::COUNTER_STRIDE] == (5 * (2 * ROUNDS - 1) - 3) * COHORT_SIZE).all()
