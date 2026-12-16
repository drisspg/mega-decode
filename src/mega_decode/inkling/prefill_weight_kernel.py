"""Gather and decode Inkling's quantized experts directly into the prefill BMM operand.

One CTA reads a native 32 x 256 scale subtile. Each lane decodes eight columns of four
rows, so one scale word serves all its rows without gathering or untiling the scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cutlass
import torch
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64, cute

if TYPE_CHECKING:
    from mega_decode.inkling import quant
from mega_decode.megakernel.constants import (
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    ROWS,
    ROWS_PER_WARP,
    TILE_K,
)
from mega_decode.megakernel.formats import BLOCK_COLUMNS, BLOCKS, LANE_WORDS, MXFP8
from mega_decode.megakernel.launch import device_gpu_arch
from mega_decode.megakernel.quant_gemv import (
    mx_scale,
    mxfp8_bf16x8,
    nvfp4_bf16x8,
    nvfp4_scale,
    scale_byte,
)


@dataclass(frozen=True)
class BlockValuesKernel:
    fmt: str

    def get_name(self) -> str:
        return f"inkling_prefill_weight_{self.fmt}"

    @cute.kernel
    def kernel(self, weight, scale, owners, out):
        st, rt, t = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32
        group = st * (TILE_K // 8) + lane
        if group < out.shape[2]:
            # Expert strides can take a matrix past 2**31 words; widen before indexing.
            e = Int64(owners[t])
            scales = scale[e, rt, st, warp, lane // (32 // BLOCKS[self.fmt])]
            row = rt * ROWS + warp * ROWS_PER_WARP
            # Issue all four loads before the first (potentially aliasing) store.
            rows = [weight[e, row + r, group, None].load() for r in range(ROWS_PER_WARP)]
            for r in cutlass.range_constexpr(ROWS_PER_WARP):
                w = rows[r]
                if cutlass.const_expr(self.fmt == MXFP8):
                    words = mxfp8_bf16x8(w[0], w[1], mx_scale(scale_byte(scales, r)))
                else:
                    words = nvfp4_bf16x8(w[0], nvfp4_scale(scales, r))
                values = cute.make_rmem_tensor((4,), Int32)
                for i in cutlass.range_constexpr(4):
                    values[i] = words[i]
                out[Int64(t), row + r, group, None].store(values.load())

    @cute.jit
    def __call__(
        self,
        weight: cute.Tensor,
        scale: cute.Tensor,
        owners: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(weight, scale, owners, out).launch(
            grid=(scale.shape[2], scale.shape[1], owners.shape[0]),
            block=(COMPUTE_THREADS, 1, 1),
            stream=stream,
        )


@jit_cache
def compile_block_values(fmt: str, gpu_arch: str):
    experts, rows, groups, tiles = (cute.sym_int() for _ in range(4))
    scales = (experts, cute.sym_int(), cute.sym_int(), COMPUTE_WARPS, BLOCKS[fmt])
    n = LANE_WORDS[fmt]
    return compile_tvm_ffi(
        BlockValuesKernel(fmt),
        make_fake_compact_tensor(Int32, (experts, rows, groups, n), assumed_align=4 * n),
        make_fake_compact_tensor(Int32, scales, assumed_align=4),
        make_fake_compact_tensor(Int32, (tiles,), assumed_align=4),
        make_fake_compact_tensor(Int32, (tiles, rows, groups, 4)),
        gpu_arch=gpu_arch,
    )


def _words(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    # Even contiguous byte views can start partway through a vector.
    if tensor.data_ptr() % alignment:
        tensor = tensor.clone()
    # Flatten first: singleton byte strides need not be divisible by four.
    return tensor.view(-1).view(torch.int32)


def unpack_block_values(
    packed: quant.QuantExperts, owners: torch.Tensor | None = None
) -> torch.Tensor:
    """Return bf16 block values in checkpoint row order, without NVFP4's global factor.

    ``owners`` gives one in-range expert index per output tile, or all experts in order.
    """
    device = packed.weight.device
    blocks = BLOCKS[packed.format]
    expected_subtiles = -(-packed.columns // TILE_K)
    expected_scale = (
        packed.experts,
        packed.rows // ROWS,
        expected_subtiles,
        COMPUTE_WARPS,
        blocks,
        ROWS_PER_WARP,
    )
    if packed.rows % ROWS or packed.columns % BLOCK_COLUMNS[packed.format]:
        raise ValueError(f"invalid packed expert shape ({packed.rows}, {packed.columns})")
    if tuple(packed.scale.shape) != expected_scale:
        raise ValueError(f"scale shape {tuple(packed.scale.shape)} != expected {expected_scale}")
    if owners is None:
        owners = torch.arange(packed.experts, dtype=torch.int32, device=device)
    else:
        owners = owners.int().contiguous()
    out = torch.empty(
        (owners.numel(), packed.rows, packed.columns), device=device, dtype=torch.bfloat16
    )
    if not out.numel():
        return out
    n = LANE_WORDS[packed.format]
    weight = _words(packed.weight, 4 * n).view(packed.experts, packed.rows, -1, n)
    scale = _words(packed.scale, 4).view(packed.scale.shape[:-1])
    # Warpdrive supplies the current PyTorch stream through the TVM-FFI environment.
    compiled = compile_block_values(packed.format, device_gpu_arch(device))
    compiled(weight, scale, owners, out.view(torch.int32).unflatten(-1, (-1, 4)))
    return out
