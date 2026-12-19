"""Boundary kernels for Glimmer's 16-token speculative block.

The drafter starts from raw [anchor, masks] and needs the absolute positions
for the whole step. The target starts from normalized [anchor, drafts]. Both
end in a weighted norm, but only the assistant rounds before the weight. Keep
ATen's FP32 reduction tree here: the layer-local norms use a different tree.
"""

from types import SimpleNamespace
from typing import Literal

import cutlass
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, cute

from mega_decode.glimmer.dims import H
from mega_decode.glimmer.head_sm100 import T
from mega_decode.glimmer.modelopt import NVFP4
from mega_decode.megakernel.act_quant import f32_op
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.quant_gemv import e4m3_scale, nvfp4_bf16x8
from mega_decode.megakernel.regmath import load_frag

THREADS = 256
STEP = 128


@cute.jit
def _dequantize(table, row, group):
    codes, scales, global_scale = table
    scale = e4m3_scale(scales[row, group])
    values = cute.make_rmem_tensor(16, BFloat16)
    packed = cute.recast_tensor(values, Int32)
    for side in cutlass.range_constexpr(2):
        words = nvfp4_bf16x8(codes[row, group * 2 + side], scale)
        for i in cutlass.range_constexpr(4):
            packed[side * 4 + i] = words[i]
    values.store((values.load().to(Float32) * global_scale[0]).to(BFloat16))
    return values


class BlockKernel(WarpSpecialized):
    """One CTA per normalized row; the unnormalized noise rows can split across columns."""

    def __init__(self, draft: bool, source: Literal["bf16", "nvfp4", "norm"]):
        self.draft, self.source = draft, source
        self.noise = draft and source != "norm"
        self.streams = 2 if draft else 1
        self.smem_plan = SmemPlan()
        if not self.noise:
            self.sync = NamedBarrier(threads=THREADS)
            self.smem_plan.buffer("Sums", Float32, align=16)
            if source == "nvfp4":
                self.smem_plan.buffer("Embedding", BFloat16, align=16)

    def get_name(self) -> str:
        mode = "draft" if self.draft else "target"
        return f"glimmer_block_{mode}_{self.source}"

    @cute.jit
    def normalize(self, x, weight, eps, dst, me):
        tiles = (H // 8 + THREADS - 1) // THREADS
        inputs = cute.make_rmem_tensor((8, tiles), BFloat16)
        weights = cute.make_rmem_tensor((8, tiles), BFloat16)
        for i in cutlass.range_constexpr(tiles):
            tile = i * THREADS + me.tid
            if tile < H // 8:
                inputs[None, i].store(load_frag(x, tile * 8, 8).load())
                if cutlass.const_expr(weight is not None):
                    weights[None, i].store(load_frag(weight, tile * 8, 8).load())
        # ATen Reduce.cuh: four independent streams per lane, 32 lanes
        # for the target, 64 for the 15 draft rows. Fold the four left
        # to right, then merge halves before the warp butterfly.
        shared = self.buffer("Sums")
        width = STEP * self.streams
        if me.tid < width:
            squares = Float32(0)
            for i in cutlass.range_constexpr(H // width):
                value = Float32(x[me.tid + i * width])
                squares += f32_op("mul.rn", value, value)
            shared[me.tid] = squares
        self.sync.sync()
        total = Float32(0)
        for i in cutlass.range_constexpr(self.streams):
            part = load_frag(shared, i * STEP + me.lane * 4, 4)
            total += part[0] + part[1] + part[2] + part[3]
        for i in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, offset=16 >> i)
        scale = cute.math.rsqrt(f32_op("mul.rn", total, Float32(1 / H)) + eps, fastmath=True)
        for i in cutlass.range_constexpr(tiles):
            tile = i * THREADS + me.tid
            if tile < H // 8:
                y = inputs[None, i].load().to(Float32) * scale
                if cutlass.const_expr(weight is not None):
                    if cutlass.const_expr(self.draft):
                        y = y.to(BFloat16).to(Float32)
                    y = y * weights[None, i].load().to(Float32)
                cute.local_tile(dst, (8,), (tile,)).store(y.to(BFloat16))

    @role(warps=range(THREADS // 32))
    @cute.jit
    def compute(self, p, *, me: Local):
        table, ids, weight, eps, positions, out = p.tensors
        row, tile, _ = cute.arch.block_idx()
        dst = out[row, None]
        if cutlass.const_expr(self.source == "norm"):
            self.normalize(table[row, None], weight, eps, dst, me)
        else:
            anchor, tail = ids
            word = Int32(anchor[0])
            if row > 0:
                word = Int32(tail[row - 1])
            if cutlass.const_expr(self.noise):
                pos, absolute = positions
                if (tile == 0) & (me.tid == 0):
                    absolute[row] = Int64(pos[0] + row + 1)
                group = tile * THREADS + me.tid
                if group < H // 16:
                    if cutlass.const_expr(self.source == "nvfp4"):
                        values = _dequantize(table, word, group)
                    else:
                        values = load_frag(table[word, None], group * 16, 16)
                    cute.autovec_copy(values, cute.local_tile(dst, (16,), (group,)))
            else:
                if cutlass.const_expr(self.source == "nvfp4"):
                    x = self.buffer("Embedding")
                    for group in cutlass.range(me.tid, H // 16, THREADS, unroll_full=True):
                        values = _dequantize(table, word, group)
                        cute.autovec_copy(values, cute.local_tile(x, (16,), (group,)))
                    self.sync.sync()
                else:
                    x = table[word, None]
                self.normalize(x, None, eps, dst, me)

    @cute.kernel
    def kernel(self, args):
        layouts = {}
        if cutlass.const_expr(not self.noise):
            layouts["Sums"] = cute.make_layout(STEP * self.streams)
            if cutlass.const_expr(self.source == "nvfp4"):
                layouts["Embedding"] = cute.make_layout(H)
        self.begin_roles(layouts=layouts)
        self.run_roles(SimpleNamespace(tensors=args))

    @cute.jit
    def __call__(self, table, ids, weight, eps: Float32, positions, out, stream: cuda.CUstream):
        tiles = (H // 16 + THREADS - 1) // THREADS if cutlass.const_expr(self.noise) else 1
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((table, ids, weight, eps, positions, out)).launch(
            **self.launch_config(grid=(out.shape[0], tiles, 1)), stream=stream
        )


@jit_cache
def compile_block(op: BlockKernel, gpu_arch: str):
    tensor = make_fake_compact_tensor
    rows = T - 1 if op.draft and not op.noise else T
    vocab = cute.sym_int()
    if op.source == "nvfp4":
        table = (
            tensor(Int32, (vocab, H // 8), assumed_align=4),
            tensor(Uint8, (vocab, H // 16), assumed_align=1),
            tensor(Float32, (1,), assumed_align=4),
        )
    else:
        table = tensor(BFloat16, (rows if op.source == "norm" else vocab, H))
    return compile_tvm_ffi(
        op,
        table,
        None
        if op.source == "norm"
        else (tensor(Int64, (1,), assumed_align=8), tensor(Int64, (T - 1,), assumed_align=8)),
        tensor(BFloat16, (H,)) if op.source == "norm" else None,
        Float32(1),
        (tensor(Int32, (1,), assumed_align=4), tensor(Int64, (T,))) if op.noise else None,
        tensor(BFloat16, (rows, H)),
        gpu_arch=gpu_arch,
    )


class BlockIO:
    """Bound embedding and final norm for a full-width greedy block."""

    @classmethod
    def bind(
        cls, embed: torch.Tensor | NVFP4, weight: torch.Tensor, eps: float, *, draft: bool
    ) -> "BlockIO | None":
        """Keep custom checkpoints outside the vector-load ABI on their existing path."""
        if not weight.is_contiguous() or weight.data_ptr() % 16:
            return None
        if isinstance(embed, NVFP4):
            if (
                not embed.weight.is_contiguous()
                or not embed.weight_scale.is_contiguous()
                or embed.weight.data_ptr() % 4
            ):
                return None
        elif not embed.is_contiguous() or embed.data_ptr() % 16:
            return None
        return cls(embed, weight, eps, draft=draft)

    def __init__(
        self, embed: torch.Tensor | NVFP4, weight: torch.Tensor, eps: float, *, draft: bool
    ):
        self.arch = hardware(embed.device).gpu_arch
        self.weight = weight
        self.eps = eps
        if isinstance(embed, NVFP4):
            self.table = (
                embed.weight.view(torch.int32),
                embed.weight_scale.view(torch.uint8),
                embed.weight_scale_2.view(1),
            )
            source = "nvfp4"
        else:
            self.table = embed
            source = "bf16"
        self.entry = BlockKernel.get_or_build(draft, source, **STRICT_CHECKS)
        self.final = BlockKernel.get_or_build(draft, "norm", **STRICT_CHECKS)

    def kernels(self) -> list[tuple]:
        return [(compile_block, op, self.arch) for op in (self.entry, self.final)]

    def embed(
        self,
        token: torch.Tensor,
        tail: torch.Tensor,
        positions: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = self.weight.new_empty(T, H)
        compile_block(self.entry, self.arch)(
            self.table, (token, tail), None, self.eps, positions, x
        )
        return x

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous() and x.data_ptr() % 16 == 0
        out = torch.empty_like(x)
        compile_block(self.final, self.arch)(x, None, self.weight, self.eps, None, out)
        return out
