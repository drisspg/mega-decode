"""Exercise the residual-to-norm handoff in the same Warpdrive compute role."""

from types import SimpleNamespace

import cutlass
import pytest
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, cute

from mega_decode.glimmer.layer_norm import normalize, residual
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS, DBUF_FLOATS
from mega_decode.megakernel.launch import device_gpu_arch

EPS, POST_EPS = 1e-5, 1e-8


class NormProbe(WarpSpecialized):
    def __init__(self, centered: bool):
        self.centered = centered
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    @role(warps=COMPUTE_WARPS, raw=True)
    @cute.jit
    def producer(self, p):
        # The weight producer must not have to join any compute barrier.
        pass

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def compute(self, p, me: Local):
        x, projection, y, weight, post = p.tensors
        db = self.buffer("DB")
        for t in cutlass.range(cute.arch.block_idx()[0], x.shape[0], cute.arch.grid_dim()[0]):
            residual(x, projection, post, POST_EPS, self.centered, t, db, self.sync, me)
            normalize(x, y, weight, EPS, self.centered, t, db, self.sync, me)

    @cute.kernel
    def kernel(self, p):
        self.begin_roles(layouts={"DB": cute.make_layout(DBUF_FLOATS)})
        self.run_roles(SimpleNamespace(tensors=p))

    @cute.jit
    def __call__(self, x, projection, y, weight, post, stream: cuda.CUstream):
        self.kernel.set_name_prefix("glimmer_norm_probe")
        self.kernel((x, projection, y, weight, post)).launch(
            **self.launch_config(grid=(2, 1, 1)), stream=stream
        )


def compile_probe(h: int, centered: bool, arch: str):
    rows = make_fake_compact_tensor(BFloat16, (cute.sym_int(), h))
    weight = make_fake_compact_tensor(BFloat16, (h,))
    return compile_tvm_ffi(
        NormProbe(centered),
        rows,
        rows,
        rows,
        weight,
        weight if centered else None,
        name=f"glimmer_norm_probe_h{h}_c{int(centered)}",
        gpu_arch=arch,
    )


def check_norm(actual, x, weight, eps, centered, skip=None):
    def finish(norm):
        if centered:
            scaled = (norm * (1 + weight.to(norm))).bfloat16()
        else:
            scaled = norm.bfloat16() * weight
        return scaled if skip is None else skip + scaled

    # The longest FP32 path has <=26 local terms, 5 shuffle adds and 7 warp adds.
    # Allow 64 FP32 eps including mean, rsqrt and scaling. Propagate both endpoints
    # through the model's BF16 boundaries, rather than relaxing near cancellation.
    margin = 64 * torch.finfo(torch.float32).eps
    z = x.double()
    high = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    eager = finish(x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps))
    low, upper = finish(high * (1 - margin)), finish(high * (1 + margin))
    for result in (eager, actual):
        valid = (result == low) | (result == upper)
        assert valid.all(), (result[~valid], low[~valid], upper[~valid])


@pytest.mark.parametrize("centered", [True, False], ids=["target", "assistant"])
@pytest.mark.parametrize("h", [256, 6656])
def test_residual_then_norm(requires_cuda, centered, h):
    if torch.cuda.get_device_capability() not in ((10, 0), (12, 1)):
        pytest.skip("Glimmer requires SM100 or SM121")
    run = compile_probe(h, centered, device_gpu_arch("cuda"))
    gen = torch.Generator(device="cuda").manual_seed(27)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    weight = rand(h)
    post = rand(h) if centered else None
    for tokens in (1, 9):
        x = rand(tokens, h)
        projection = rand(tokens, h)
        projection[0].zero_()  # initial norm with no residual update
        if tokens > 1:
            projection[1].mul_(1e-4)  # post_eps matters
            projection[2].zero_()
            x[2].mul_(1e-3)  # input eps matters
            projection[3].zero_()
            x[3].zero_()
        before = x.clone()
        y = torch.full_like(x, torch.nan)
        run(x, projection, y, weight, post)
        if centered:
            check_norm(x, projection, post, POST_EPS, True, before)
        else:
            assert torch.equal(x, before + projection)
        check_norm(y, x, weight, EPS, centered)
