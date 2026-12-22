"""The one-token visit's expert selection, run alone on tagged router logits."""

from typing import NamedTuple

import pytest
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from mega_decode.inkling.mlp_half import MlpHalf
from mega_decode.megakernel.device import current_device, hardware

EXPERTS, TOP_K, EPOCH = 256, 8, 3
FLOATS = 5 * TOP_K  # experts and weights, then room for the slots of 32 picks


class Params(NamedTuple):
    logits: cute.Tensor
    router_bias: cute.Tensor
    route: cute.Tensor


class Route(MlpHalf):
    def __init__(self):
        self.experts, self.top_k, self.route_scale = EXPERTS, TOP_K, 1.0

    @cute.jit
    def __call__(self, logits, bias, out, stream: cuda.CUstream):
        self.kernel(logits, bias, out).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, logits, bias, out):
        route = cute.make_tensor(out.iterator, cute.make_layout((1, FLOATS)))
        p = Params(logits, bias, route)
        self.route(p, cute.arch.thread_idx()[0], Int32(EPOCH), 0)


@jit_cache(persistent=False)
def compile_route(gpu_arch: str):
    return compile_tvm_ffi(
        Route(),
        make_fake_compact_tensor(Int64, (EXPERTS,), assumed_align=32),
        make_fake_compact_tensor(Float32, (EXPERTS,)),
        make_fake_compact_tensor(Float32, (FLOATS,)),
        name="inkling_route_probe",
        gpu_arch=gpu_arch,
    )


@pytest.mark.usefixtures("requires_sm100_or_sm121")
@pytest.mark.parametrize("nans", [0, 3, EXPERTS])
def test_route_picks_top_k_experts(nans):
    """NaN scores rank first, as in torch.topk, and cannot select more than top_k experts:
    every extra one would write past the routing buffer."""
    device = current_device()
    generator = torch.Generator(device).manual_seed(5)
    logits = torch.randn(EXPERTS, device=device, generator=generator)
    bias = 0.1 * torch.randn(EXPERTS, device=device, generator=generator)
    logits[torch.randperm(EXPERTS, device=device, generator=generator)[:nans]] = torch.nan
    words = (logits.view(torch.int32).long() & 0xFFFFFFFF) | (EPOCH << 32)
    out = torch.full((FLOATS,), -1.0, device=device)
    compile_route(hardware(device).gpu_arch)(words, bias, out)

    scores = logits.sigmoid() + bias
    if nans < EXPERTS:
        expected = scores.topk(TOP_K).indices.sort().values
    else:
        expected = torch.arange(TOP_K, device=device)  # ties go to the lower index
    assert torch.equal(out[:TOP_K].long(), expected)
    assert out[TOP_K : 2 * TOP_K].isnan().all() == (nans > 0)
    assert (out[2 * TOP_K :] == -1).all()
