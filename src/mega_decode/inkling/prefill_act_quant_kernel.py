"""Quantize Inkling prefill activations with the decoder's exact block arithmetic.

One shape-generic launch per format. NVFP4 reduces each row in one CTA, then rereads it
with the row's scales. MXFP8 blocks are independent, so CTAs span the flattened matrix.
In both cases a lane owns eight consecutive bf16 values, including through the store.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import cutlass
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute

if TYPE_CHECKING:
    from mega_decode.inkling.act_quant import ActivationQuant
from mega_decode.megakernel.act_quant import (
    block_max,
    cta_max,
    f32_op,
    mxfp8_block,
    nvfp4_block,
    nvfp4_globals,
)
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from mega_decode.megakernel.formats import BLOCK_COLUMNS, NVFP4
from mega_decode.megakernel.launch import device_gpu_arch
from mega_decode.megakernel.regmath import bf16x8_to_f32, load_tile, red_layout


@cute.jit
def quantize_tile(src, dst, tile, live, scales):
    # The shuffles in both block quantizers must see every lane, even in the last warp.
    raw = cute.make_rmem_tensor((8,), BFloat16)
    raw.fill(0.0)
    if live:
        cute.autovec_copy(cute.local_tile(src, (8,), (tile,)), raw)
    x = bf16x8_to_f32(raw)
    if cutlass.const_expr(scales is not None):
        values, _, _ = nvfp4_block(x, scales, lanes=2)
    else:
        values, _, _ = mxfp8_block(x, lanes=4)
    if live:
        words = cute.make_rmem_tensor((4,), Int32)
        for j in cutlass.range_constexpr(4):
            words[j] = values[j]
        cute.autovec_copy(cute.recast_tensor(words, BFloat16), cute.local_tile(dst, (8,), (tile,)))


class ActivationKernel(WarpSpecialized):
    def __init__(self, fmt: str):
        self.fmt = fmt
        if fmt == NVFP4:
            self.smem_plan = SmemPlan()
            self.smem_plan.buffer("RED", Float32, align=16)
            self.csync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self) -> str:
        return f"inkling_prefill_act_quant_{self.fmt}"

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def quantize(self, p, *, me: Local):
        rows, columns = p.x.shape
        block = cute.arch.block_idx()[0]
        if cutlass.const_expr(self.fmt == NVFP4):
            src, dst = p.x[Int64(block), None], p.out[Int64(block), None]
            tiles = columns // 8
            stripes = cute.ceil_div(tiles, COMPUTE_THREADS)
            # max.f32 drops NaNs, so starting from zero also handles all-NaN rows.
            m = Float32(0.0)
            for stripe in cutlass.range(stripes):
                tile = stripe * COMPUTE_THREADS + me.tid
                if tile < tiles:
                    x = bf16x8_to_f32(load_tile(src, tile, 8))
                    m = f32_op("max", m, block_max(x, 8))
            amax = cta_max(self.buffer("RED"), self.csync, (m,), 0, me.warp, me.lane)[0]
            if me.tid == 0:
                p.amax[block] = amax
            scales = nvfp4_globals(amax)
            for stripe in cutlass.range(stripes):
                tile = stripe * COMPUTE_THREADS + me.tid
                quantize_tile(src, dst, tile, tile < tiles, scales)
        else:
            size = Int64(rows) * columns
            layout = cute.make_layout(size)
            src = cute.make_tensor(p.x.iterator, layout)
            dst = cute.make_tensor(p.out.iterator, layout)
            tile = Int64(block) * COMPUTE_THREADS + me.tid
            quantize_tile(src, dst, tile, tile < size // 8, None)

    @cute.kernel
    def kernel(self, x, out, amax):
        if cutlass.const_expr(self.fmt == NVFP4):
            self.begin_roles(layouts={"RED": red_layout(1)})
        else:
            self.begin_roles()
        self.run_roles(SimpleNamespace(x=x, out=out, amax=amax), entry_sync=False)

    @cute.jit
    def __call__(
        self, x: cute.Tensor, out: cute.Tensor, amax: cute.Tensor | None, stream: cuda.CUstream
    ):
        rows, columns = x.shape
        if cutlass.const_expr(self.fmt == NVFP4):
            blocks = rows
        else:
            blocks = Int32(cute.ceil_div(Int64(rows) * columns, COMPUTE_THREADS * 8))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(x, out, amax).launch(**self.launch_config(grid=(blocks, 1, 1)), stream=stream)


@jit_cache
def compile_act_quant(fmt: str, gpu_arch: str):
    rows, columns = cute.sym_int(), cute.sym_int(divisibility=BLOCK_COLUMNS[fmt])
    return compile_tvm_ffi(
        ActivationKernel(fmt),
        make_fake_compact_tensor(BFloat16, (rows, columns), assumed_align=16),
        make_fake_compact_tensor(BFloat16, (rows, columns), assumed_align=16),
        make_fake_compact_tensor(Float32, (rows,), assumed_align=4) if fmt == NVFP4 else None,
        gpu_arch=gpu_arch,
    )


def quantize_dequantize(
    quant: ActivationQuant, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return bf16 block values and, only for NVFP4, the fp32 maximum magnitude per row."""
    fmt = quant.format
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("expected a 2D CUDA bfloat16 tensor")
    rows, columns = x.shape
    if columns % BLOCK_COLUMNS[fmt]:
        raise ValueError(f"{fmt} requires a multiple of {BLOCK_COLUMNS[fmt]} columns")
    out = x.new_empty(x.shape)
    amax = x.new_empty(rows, dtype=torch.float32) if fmt == NVFP4 else None
    if not x.numel():
        if amax is not None:
            amax.zero_()
        return out, amax
    x = x.contiguous()
    if x.data_ptr() % 16:  # contiguous views can start partway through a vector
        x = x.clone()
    # compile_tvm_ffi supplies the current PyTorch stream for x.device.
    compile_act_quant(fmt, device_gpu_arch(x.device))(x, out, amax)
    return out, amax
