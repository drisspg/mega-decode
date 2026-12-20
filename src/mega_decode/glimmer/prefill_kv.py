"""Device-positioned appends for a Glimmer prefill chunk.

A capacity-sized index_copy_ could write past the live rows into read-only
or unbacked pages. Each warp instead copies one target K/V row or one
assistant head, writing only the absolute interval [start, start + live).
For NVFP4, lanes 0..15 own K and 16..31 own V. Each decodes one 16-value
block from the read-only prefix or its freshly encoded registers into a
shared BF16 attention workspace.
"""

from types import SimpleNamespace
from typing import Literal

import cutlass
import torch
from attn_gym.warpdrive import Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Uint8, cute

from mega_decode.megakernel import kv_quant
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.formats import NVFP4
from mega_decode.megakernel.kv_cache import NVFP4Planes
from mega_decode.megakernel.regmath import load_frag

from . import ref
from .dims import DRAFT_HEADS, D, K
from .prefill_config import CAPACITY
from .prefill_rows import WARPS, Angles, normalized_head, rotate_half


@cute.jit
def _packed(src, planes, dst, row, start, ch):
    codes, scales = planes
    words, byte = [Int32(0), Int32(0)], Int32(0)
    if row < start:
        stored = kv_quant.code_words(codes[row, None], ch, 2)
        words = [stored[0], stored[1]]
        byte = kv_quant.scale_of(scales[row, None], ch)
    else:
        frag = load_frag(src[row - start, None], ch, 16)
        words, byte = kv_quant.nvfp4_kv_block([Float32(frag[i]) for i in range(16)])
        kv_quant.store_nvfp4_block(codes[row, None], scales[row, None], ch, words, byte)
    decoded = kv_quant.nvfp4_kv_values(words, byte)
    values = cute.make_rmem_tensor(8, Int32)
    for j in cutlass.range_constexpr(8):
        values[j] = decoded[j]
    cute.local_tile(dst[row, None], (16,), (ch // 16,)).store(
        cute.recast_tensor(values, BFloat16).load()
    )


class Append(WarpSpecialized):
    def __init__(self, name: Literal["target", "draft", "packed"]):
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
        if cutlass.const_expr(self.name == "packed"):
            k, v, keys, values, out_k, out_v = args
            for row in cutlass.range(first, start + live, CAPACITY, unroll=1):
                if me.lane < 16:
                    _packed(k, keys, out_k, row, start, me.lane * 16)
                else:
                    _packed(v, values, out_v, row, start, (me.lane - 16) * 16)
        elif cutlass.const_expr(self.name == "draft"):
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
        length = cute.sym_int()
        dst = tensor(BFloat16, (length, K))
        if op.name == "packed":
            planes = (
                tensor(Uint8, (length, K // 2)),
                tensor(Uint8, (length, K // 16), assumed_align=8),
            )
            args = src, src, planes, planes, dst, dst
        else:
            args = src, src, dst, dst
    return compile_tvm_ffi(op, meta, args, gpu_arch=gpu_arch)


def kernels(arch: str, *, draft: bool, packed: bool) -> list[tuple]:
    names = ["target", "draft"] if draft else ["target"]
    if packed:
        names.append("packed")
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


def _planes(store: NVFP4Planes) -> tuple[torch.Tensor, torch.Tensor]:
    if not (
        store.codes.is_contiguous()
        and store.scales.is_contiguous()
        and store.codes.data_ptr() % 16 == 0
        and store.scales.data_ptr() % 8 == 0
    ):
        raise ValueError("expected aligned contiguous NVFP4 Glimmer prefill planes")
    return store.codes.flatten(1), store.scales.view(torch.uint8).flatten(1)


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
    fmt, keys, values = cache.layer(layer)
    if fmt == NVFP4:
        planes = _planes(keys), _planes(values)
        keys, values = cache.workspace()
        name = "packed"
    else:
        planes = ()
        name = "target"
    _check(meta.device, k, v, keys, values)
    args = k.flatten(1), v.flatten(1), *planes, keys.flatten(1), values.flatten(1)
    compile_append(Append.get_or_build(name, **STRICT_CHECKS), arch)(meta, args)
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
