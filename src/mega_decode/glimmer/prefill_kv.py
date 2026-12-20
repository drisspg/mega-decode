"""Device-positioned appends for a Glimmer prefill chunk.

A capacity-sized index_copy_ could write past the live rows into read-only
or unbacked pages. Each warp instead copies one target K/V row or one
assistant head, writing only the absolute interval [start, start + live).
"""

from types import SimpleNamespace
from typing import Literal

import cutlass
import torch
from attn_gym.warpdrive import Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.regmath import load_frag

from . import ref
from .prefill_config import CAPACITY
from .prefill_rows import WARPS, Angles, D, K, normalized_head, rotate_half

DRAFT_HEADS = 8


class Append(WarpSpecialized):
    def __init__(self, name: Literal["target", "draft"]):
        self.name = name
        self.smem_plan = SmemPlan()

    def get_name(self) -> str:
        return f"glimmer_prefill_append_{self.name}"

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        meta, args = p.tensors
        start, live = meta[0], meta[1]
        block, _, _ = cute.arch.block_idx()
        first = block * WARPS + me.warp
        if cutlass.const_expr(self.name == "draft"):
            k, v, keys, values, weight, eps, cos, sin = args
            for index in cutlass.range(first, live * DRAFT_HEADS, CAPACITY, unroll=1):
                row = index // DRAFT_HEADS
                dst = index + start * DRAFT_HEADS
                norm = normalized_head(load_frag(k[index, None], me.lane * 4, 4), eps)
                weighted = norm * load_frag(weight, me.lane * 4, 4).load()
                key = rotate_half(weighted, cos[row, None], sin[row, None], me.lane)
                cute.local_tile(keys[dst, None], (4,), (me.lane,)).store(key)
                tile = cute.local_tile(values[dst, None], (4,), (me.lane,))
                tile.store(load_frag(v[index, None], me.lane * 4, 4).load())
        else:
            k, v, keys, values = args
            if first < live:
                for src, dst in ((k, keys), (v, values)):
                    tile = cute.local_tile(dst[start + first, None], (8,), (me.lane,))
                    tile.store(load_frag(src[first, None], me.lane * 8, 8).load())

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts={})
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def __call__(self, meta, args, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((meta, args)).launch(
            **self.launch_config(grid=(CAPACITY // WARPS, 1, 1)), stream=stream
        )


@jit_cache
def compile_append(op: Append, gpu_arch: str):
    tensor = make_fake_compact_tensor
    meta = tensor(Int32, (2,), assumed_align=4)
    if op.name == "draft":
        src = tensor(BFloat16, (CAPACITY * DRAFT_HEADS, D))
        dst = tensor(BFloat16, (cute.sym_int(), D))
        angles = tensor(BFloat16, (CAPACITY, D // 2))
        args = src, src, dst, dst, tensor(BFloat16, (D,)), Float32(1), angles, angles
    else:
        src = tensor(BFloat16, (CAPACITY, K))
        dst = tensor(BFloat16, (cute.sym_int(), K))
        args = src, src, dst, dst
    return compile_tvm_ffi(op, meta, args, gpu_arch=gpu_arch)


def kernels(arch: str, *, draft: bool) -> list[tuple]:
    names = ["target", "draft"] if draft else ["target"]
    return [(compile_append, Append.get_or_build(name, **STRICT_CHECKS), arch) for name in names]


def _check(device: torch.device, *planes: torch.Tensor) -> None:
    for plane in planes:
        if not (
            plane.device == device
            and plane.dtype == torch.bfloat16
            and plane.is_contiguous()
            and plane.data_ptr() % 16 == 0
            and plane.numel() < 2**31
        ):
            raise ValueError("expected contiguous, 16-byte aligned BF16 Glimmer prefill planes")


def kv(
    cache: ref.Cache,
    layer: int,
    chunk: ref.Chunk,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    meta: torch.Tensor,
    arch: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, keys, values = cache.layer(layer)
    _check(meta.device, k, v, keys, values)
    args = tuple(t.flatten(1) for t in (k, v, keys, values))
    compile_append(Append.get_or_build("target", **STRICT_CHECKS), arch)(meta, args)
    return keys, values


def draft_kv(
    cache: ref.Cache,
    layer: int,
    k: torch.Tensor,
    v: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    meta: torch.Tensor,
    arch: str,
    angles: Angles,
) -> None:
    planes = k, v, cache.k[layer], cache.v[layer]
    _check(meta.device, *planes, weight)
    args = (*(t.view(-1, D) for t in planes), weight, eps, angles.cos, angles.sin)
    compile_append(Append.get_or_build("draft", **STRICT_CHECKS), arch)(meta, args)
