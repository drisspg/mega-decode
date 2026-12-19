"""Glimmer prefill projections on datacenter Blackwell.

One CTA multiplies W[128,K] by X[rows,K].T, for at most 256 live rows.
Warp 4 streams K256 panels of the checkpoint's codes and scales. Four
warpgroups each expand a K64 quarter into BF16 tensor memory. Warp 5 loads
activations, clipping TMA at the device row count. Warp 6 consumes both
rings in ascending K16 order. Warps 0-3 each drain 32 features of the FP32
accumulator, applying the tensor scales before the only BF16 rounding.
"""

from collections.abc import Iterable
from types import SimpleNamespace

import cutlass
import cutlass.utils.blackwell_helpers as sm100
import torch
from attn_gym.warpdrive import (
    Consumer,
    Instance,
    Local,
    Producer,
    Ring,
    Sharing,
    SmemPlan,
    StageView,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.ragged_tma import (
    make_fake_tma_slots,
    make_ragged_tma,
    new_tma_slots,
    ragged_load,
    segment_descriptors,
    tma_slot_rows,
)
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Uint8, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from mega_decode.glimmer import layer_quant, modelopt, ref
from mega_decode.glimmer.prefill_config import CAPACITY
from mega_decode.glimmer.target_sm100 import token_mma
from mega_decode.megakernel.act_quant import store_block_values
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.quant_gemv import nvfp4_k64
from mega_decode.megakernel.regmath import load_frag
from mega_decode.megakernel.ring import tma_atom, tma_partition

M, K = 128, 64
CODES = (M, 64)  # Four E2M1 codes per BF16 storage element.
SCALES = (M, 16)
DECODE_GROUPS = [range(i, i + 4) for i in (8, 12, 16, 20)]


def panel(rows: int, *stages):
    """SW128 rows of K64 activations or K256 packed weights."""
    layout = cute.make_ordered_layout((rows, K, *stages), order=(1, 0, 2)[: 2 + len(stages)])
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)


@cute.jit
def live_strip(live, out, strip, width: cutlass.Constexpr):
    """Return the first token and live width; a nonpositive width skips the CTA."""
    start = strip * width
    return start, cutlass.min(cutlass.min(live[0], out.shape[0]) - start, Int32(width))


@cute.jit
def activation_tma(op, x, slots, rows: cutlass.Constexpr, tiles: cutlass.Constexpr):
    """One SW128 activation panel, with a descriptor slot per feature tile."""
    return make_ragged_tma(op, x, panel(rows), slots, tiles)


@dsl_user_op
def issue_panel(a, b, acc, rows, accumulate, *, loc=None, ip=None):
    """Issue a K64 panel at the smallest legal token width (a multiple of eight).

    CuTe fixes the MMA shape statically. Only N in the tcgen05 instruction
    descriptor varies at runtime: M=128, BF16 operands, FP32 accumulator.
    A advances eight TMEM columns and B two 16-byte units per K16.
    """
    desc = (1 << 27) | (((rows + 7) >> 3) << 17) | (1 << 10) | (1 << 7) | (1 << 4)
    asm = [
        ".reg .pred leader, add; .reg .b32 a; .reg .b64 b;",
        "elect.sync _|leader, -1; setp.ne.u32 add, $4, 0;",
    ]
    for d in range(4):
        asm.extend(
            (
                f"add.u32 a, $0, {d * 8}; add.u64 b, $1, {d * 2};",
                "@leader tcgen05.mma.cta_group::1.kind::f16 [$2], [a], b, $3, add;",
                "mov.pred add, 1;",
            )
        )
    args = (a, b, acc, Int32(desc), Int32(accumulate))
    llvm.inline_asm(
        None,
        [v.ir_value(loc=loc, ip=ip) for v in args],
        "{\n" + "\n".join(asm) + "\n}",
        "r,l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


class Gemm(WarpSpecialized):
    def __init__(self, n: int, k: int):
        self.n, self.k = n, k
        # K and V have only two (target) or eight (assistant) feature tiles.
        # Shorter strips spread them across more SMs without extra waves.
        self.rows = 64 if n == 256 else 128 if n == 1024 else 256
        self.tile = (M, self.rows, K)
        self.slots = tma_slot_rows(1, self.rows, n // M)
        self.smem_plan = SmemPlan()
        codes = self.smem_plan.buffer("Codes", BFloat16, align=1024)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        b = self.smem_plan.buffer("B", BFloat16, align=1024)
        self.raw = Ring(
            5,
            Tma(M * (CODES[1] * 2 + SCALES[1])),
            Warps,
            buffer={"Codes": codes, "Scales": scales},
        )
        self.decoded = Ring(
            8, Warps, Umma, producer_sharing=Sharing.ROUND_ROBIN, commit_fence="tmem_store"
        )
        self.b = Ring(4, Tma(self.rows * K * 2), Umma, buffer={"B": b})
        self.acc = Ring(1, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = (
            TmemPlan().region("Decoded", K // 2, self.decoded.n).region("Acc", self.rows)
        )

    def get_name(self) -> str:
        return f"glimmer_prefill_nvfp4_{self.n}_{self.k}"

    @role(warps=4, regs=56)
    @cute.jit
    def load_weights(self, p, *, raw: Producer):
        wa, wt = p.codes
        sa, st = p.scales
        for k in cutlass.range(self.k // 256, unroll=1):
            with raw.produce() as h:
                wd, wg = tma_partition(wa, h.data["Codes"], wt, CODES)
                sd, sg = tma_partition(sa, h.data["Scales"], st, SCALES)
                cute.copy(wa, wg[None, p.tile, k], wd, tma_bar_ptr=h.barrier)
                cute.copy(sa, sg[None, p.tile, k], sd, tma_bar_ptr=h.barrier)
        return raw

    @role(warps=5, regs=56)
    @cute.jit
    def load_x(self, p, *, b: Producer):
        # Only the first strip can need a private descriptor (live < rows).
        # In that strip one warp per feature tile owns its slot for this launch.
        (desc,) = segment_descriptors((p.x,), p.start + p.rows, p.tile)
        b = b.views(B=p.box)
        for k in cutlass.range(self.k // K, unroll=1):
            with b.produce() as h:
                ragged_load(p.x, h.view("B"), (p.start, p.rows), (k,), h.barrier, desc)
        return b

    @role(warps=DECODE_GROUPS, regs=88, shared_body=True)
    @cute.jit
    def decode(
        self, p, *, raw: Consumer, decoded: Producer, me: Local, group: Instance, tmem: Tmem
    ):
        layout = cute.make_layout((M, K // 2, self.decoded.n), stride=(1 << 16, 1, K // 2))
        target = cute.make_tensor(tmem.ptr("Decoded"), layout)
        store = tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE)
        copy = tcgen05.make_tmem_copy(cute.make_copy_atom(store, Float32), target[None, None, 0])
        part = copy.get_slice(me.tid)
        shape = part.partition_S(cute.make_identity_tensor((M, K // 2))).shape
        for _ in cutlass.range(self.k // 256, unroll=1):
            with raw.consume() as packed:
                row = packed.data["Codes"][me.tid, None]
                words = [
                    cute.recast_tensor(load_frag(row, group * 16 + offset, 8), Int32)
                    for offset in (0, 8)
                ]
                scales = cute.recast_tensor(packed.data["Scales"][me.tid, None], Int32)
                sf = scales[group]
            regs = nvfp4_k64(words, sf, shape)
            with decoded.produce() as ready:
                dst = target[None, None, ready.index]
                cute.copy(copy, cute.recast_tensor(regs, Float32), part.partition_D(dst))
        return raw, decoded

    @role(warps=6, regs=56)
    @cute.jit
    def mma(self, p, *, decoded: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        dst = tmem.ptr("Acc").toint()
        b = b.views(B=p.fragment)
        with acc.produce():
            for k in cutlass.range(self.k // K, unroll=1):
                with decoded.consume() as a, b.consume() as x:
                    weight = tmem.ptr("Decoded") + a.index * (K // 2)
                    inputs = x.view("B", None, None, 0, read=True, by="umma")
                    issue_panel(
                        weight.toint(),
                        tcgen05.smem_descriptor_to_int(inputs.iterator),
                        dst,
                        p.rows,
                        k != 0,
                    )
        return decoded, b, acc

    @role(warps=range(4), regs=72)
    @cute.jit
    def finish(self, p, *, acc: Consumer, tmem: Tmem, me: Local):
        layout = cute.make_layout((M, 8), stride=(1 << 16, 1))
        src = cute.make_tensor(tmem.ptr("Acc"), layout)
        load = tcgen05.Ld32x32bOp(tcgen05.Repetition.x8)
        part = tcgen05.make_tmem_copy(cute.make_copy_atom(load, Float32), src).get_slice(me.tid)
        shape = part.partition_D(cute.make_identity_tensor(src.shape)).shape
        scale = p.scale[0]
        with acc.consume():
            for col in cutlass.range(0, p.rows, 8, unroll=4):
                values = cute.make_rmem_tensor(shape, Float32)
                cute.copy(
                    part, part.partition_S(cute.make_tensor(src.iterator + col, layout)), values
                )
                raw = cute.make_rmem_tensor(shape, BFloat16)
                raw.store((values.load() * scale).to(BFloat16))
                for i in cutlass.range_constexpr(8):
                    if col + i < p.rows:
                        p.out[p.start + col + i, p.tile * M + me.tid] = raw[i]
        return acc

    @cute.kernel
    def kernel(self, mma, codes, scales, x, b_layout, scale, live, out):
        tile, strip, _ = cute.arch.block_idx()
        start, rows = live_strip(live, out, strip, self.rows)
        if rows > 0:
            self.begin_roles(
                layouts={
                    "Codes": panel(M, self.raw.n),
                    "Scales": cute.make_ordered_layout((*SCALES, self.raw.n), order=(1, 0, 2)),
                    "B": b_layout,
                }
            )
            b = self.buffer("B")
            box = cute.make_tensor(b.iterator, panel(self.rows, self.b.n).outer)
            self.run_roles(
                SimpleNamespace(
                    tile=tile,
                    start=start,
                    rows=rows,
                    codes=codes,
                    scales=scales,
                    x=x,
                    box=StageView(box, axis=2),
                    fragment=StageView(mma.make_fragment_B(b), axis=3),
                    scale=scale,
                    out=out,
                )
            )

    @cute.jit
    def __call__(self, x, w, scales, scale, live, slots, out, stream: cuda.CUstream):
        mma = token_mma(M, self.rows, tcgen05.OperandSource.TMEM)
        b_layout = sm100.make_smem_layout_b(mma, self.tile, BFloat16, self.b.n)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        inputs = activation_tma(op, x, slots, self.rows, self.n // M)
        codes = cpasync.make_tiled_tma_atom(op, w, panel(M), CODES)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma, codes, tma_atom(scales, SCALES), inputs, b_layout, scale, live, out
        ).launch(**self.launch_config(grid=(self.n // M, CAPACITY // self.rows, 1)), stream=stream)


@jit_cache
def compile_gemm(op: Gemm, gpu_arch: str):
    rows = cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (rows, op.k)),
        make_fake_compact_tensor(BFloat16, (op.n, op.k // 4)),
        make_fake_compact_tensor(Uint8, (op.n, op.k // 16)),
        make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        make_fake_tma_slots(),
        make_fake_compact_tensor(BFloat16, (rows, op.n)),
        gpu_arch=gpu_arch,
    )


class Activations(WarpSpecialized):
    """Quantize each live block once, not once per output-feature tile."""

    def __init__(self):
        self.ctas = 512

    def get_name(self) -> str:
        return "glimmer_prefill_nvfp4_activations"

    @role(warps=range(4))
    @cute.jit
    def quantize(self, p, *, me: Local):
        start = cute.arch.block_idx()[0] * 128 + me.tid
        # A replay can change live without changing the captured activation shape.
        count = cutlass.min(p.live[0], p.x.shape[0]) * (p.x.shape[1] // 16)
        scale = layer_quant._nvfp4_global_scale(p.scale)
        flat = cute.make_layout(cute.size(p.x))
        x, out = cute.make_tensor(p.x.iterator, flat), cute.make_tensor(p.out.iterator, flat)
        for block in cutlass.range(start, count, 128 * self.ctas, unroll=1):
            # ModelOpt's scaled < 0 sign test treats an input -0 as +0.
            values = load_frag(x, block * 16, 16)
            values.store(values.load() + BFloat16(0.0))
            words = cute.recast_tensor(values, Int32)
            lo, hi = layer_quant.quantize_nvfp4_block(
                cute.local_tile(words, (4,), (0,)), cute.local_tile(words, (4,), (1,)), scale
            )
            store_block_values(out, block * 2, lo)
            store_block_values(out, block * 2 + 1, hi)

    @cute.kernel
    def kernel(self, x, scale, live, out):
        self.begin_roles()
        self.run_roles(SimpleNamespace(x=x, scale=scale, live=live, out=out), entry_sync=False)

    @cute.jit
    def __call__(self, x, scale, live, out, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(x, scale, live, out).launch(
            **self.launch_config(grid=(self.ctas, 1, 1)), stream=stream
        )


@jit_cache
def compile_activations(op: Activations, gpu_arch: str):
    shape = (cute.sym_int(), cute.sym_int(divisibility=16))
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, shape),
        make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        make_fake_compact_tensor(BFloat16, shape),
        gpu_arch=gpu_arch,
    )


def supports(weight: modelopt.Projection, device: torch.device) -> bool:
    """Whether the TMA boxes, strides, alignment and int32 offsets are valid."""
    if not isinstance(weight, modelopt.NVFP4) or weight.device != device:
        return False
    n, pairs = weight.weight.shape
    k = pairs * 2
    return (
        min(n, k) > 0
        and n % M == k % 256 == 0
        and max(n * k, n * CAPACITY, k * CAPACITY) < 2**31
        and weight.weight.data_ptr() % 16 == weight.weight_scale.data_ptr() % 16 == 0
    )


class Projections:
    """A stream-ordered set of projections sharing one live count and TMA workspace.

    The caller sets ``live[0]`` on device before a chunk. Inputs may have up to
    CAPACITY rows. Only the live prefix of each fresh output is initialized.
    """

    def __init__(self, weights: Iterable[modelopt.NVFP4], live: torch.Tensor):
        if live.dtype != torch.int32 or live.shape != (1,):
            raise ValueError("expected one int32 live count")
        self.live = live
        hw = hardware(live.device)
        if not hw.tcgen05:
            raise ValueError("Glimmer prefill GEMM requires SM100 or SM103")
        self.arch = hw.gpu_arch
        self.args = {}
        for weight in weights:
            if not supports(weight, live.device):
                raise ValueError("expected aligned NVFP4 tiles on the live count's device")
            n, pairs = weight.weight.shape
            op = Gemm.get_or_build(n, pairs * 2, **STRICT_CHECKS)
            scale = weight.weight_scale_2
            act = weight.input_scale
            if act is not None:
                scale = scale * act
                act = act.view(1)
            self.args[weight] = (
                op,
                weight.weight.view(torch.bfloat16),
                weight.weight_scale.view(torch.uint8),
                scale.view(1),
                act,
            )
        self.slots = new_tma_slots(max(args[0].slots for args in self.args.values()), live.device)
        self.activation = Activations.get_or_build(**STRICT_CHECKS)

    def kernels(self) -> list[tuple]:
        calls = [(compile_gemm, op, self.arch) for op, *_ in self.args.values()]
        if any(args[-1] is not None for args in self.args.values()):
            calls.append((compile_activations, self.activation, self.arch))
        return list(dict.fromkeys(calls))

    def linear(self, x: torch.Tensor, weight: modelopt.Projection) -> torch.Tensor:
        args = self.args.get(weight)
        if args is None:
            return ref.linear(x, weight)
        op, codes, blocks, scale, act = args
        if (
            x.device != self.live.device
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != op.k
            or not 0 < x.shape[0] <= CAPACITY
        ):
            raise ValueError(
                f"expected BF16 activations with up to {CAPACITY} rows of width {op.k}"
            )
        if not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError("expected contiguous 16-byte aligned BF16 activations")
        if act is not None:
            quantized = torch.empty_like(x)
            compile_activations(self.activation, self.arch)(x, act, self.live, quantized)
            x = quantized
        out = x.new_empty((x.shape[0], op.n))
        compile_gemm(op, self.arch)(x, codes, blocks, scale, self.live, self.slots, out)
        return out
