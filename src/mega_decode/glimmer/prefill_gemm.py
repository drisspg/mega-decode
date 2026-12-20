"""Glimmer prefill projections on datacenter Blackwell.

One CTA multiplies W[128,K] by X[rows,K].T, for at most 256 live rows.
Independent outputs occupy adjacent feature ranges of one grid. Each
range keeps its own weights, tensor scale and compact destination.
Warp 4 streams weight panels. Warp 5 loads activations, clipping TMA at
the device row count. Warps 0-3 each drain 32 features of the FP32
accumulator, applying any tensor scales before the only BF16 rounding.

For SwiGLU, visit gate then up in the same CTA. Four drain warpgroups
hold 64 token columns each in registers. The producer roles below shift
by 12 warps; the input is prepared once but its panels are loaded twice.

Dense: warp 4 reads K64 panels of packed or row-major BF16 into shared memory.
Gemm: warp 4 reads K256 panels of NVFP4 codes and scales. Four warpgroups
each expand a K64 quarter into BF16 tensor memory. In both cases warp 6
issues BF16 products in ascending K16 order.
NativeGemm: warp 7 streams both plain scale planes. One warpgroup transposes
them into tensor memory. Warp 6 issues four block-scaled K64 products per
panel directly from the packed operands in shared memory.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from typing import ClassVar, NamedTuple

import cutlass
import cutlass.utils.blackwell_helpers as sm100
import torch
from attn_gym.warpdrive import (
    Consumer,
    Instance,
    Local,
    Producer,
    Ring,
    RoleConfig,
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
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles
from attn_gym.warpdrive.tmem import TMEM_COLS
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float4E2M1FN, Float8E4M3FN, Float32, Int32, Uint8, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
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
    """SW128 rows of K64 BF16 or K256 packed operands."""
    layout = cute.make_ordered_layout((rows, K, *stages), order=(1, 0, 2)[: 2 + len(stages)])
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)


def _scale_layout(rows, *stages):
    return cute.make_ordered_layout((rows, SCALES[1], *stages), order=(1, 0, 2)[: 2 + len(stages)])


def _a_fragment(mma, a):
    return StageView(mma.make_fragment_A(a), axis=3)


def _storage_box(tensor, rows, stages):
    # TMA sees 64 BF16 storage words per row even when UMMA reads K256 E2M1.
    ptr = cute.recast_ptr(tensor.iterator, dtype=BFloat16)
    return StageView(cute.make_tensor(ptr, panel(rows, stages).outer), axis=2)


@cute.jit
def live_strip(live, out, strip, width: cutlass.Constexpr):
    """Return the first token and live width; a nonpositive width skips the CTA."""
    start = strip * width
    return start, cutlass.min(cutlass.min(live[0], out.shape[0]) - start, Int32(width))


@cute.jit
def activation_tma(op, x, slots, rows: cutlass.Constexpr, tiles: cutlass.Constexpr):
    """One SW128 activation panel, with a descriptor slot per feature tile."""
    return make_ragged_tma(op, x, panel(rows), slots, tiles)


class Bf16Operand(Enum):
    """K16 step in TMEM columns or 16-byte SMEM descriptor units."""

    TMEM = "tmem", 8
    SMEM_K = "smem_k", 2
    SMEM_MN = "smem_mn", 128

    def __init__(self, kind: str, step: int):
        self.step = step


@dsl_user_op
def issue_panel(a, b, acc, rows, accumulate, source: Bf16Operand, *, loc=None, ip=None):
    """Issue a K64 panel at the smallest legal token width (a multiple of eight).

    CuTe fixes the MMA shape statically. Only N in the tcgen05 instruction
    descriptor varies at runtime: M=128, BF16 operands, FP32 accumulator.
    MN-major A has 64 contiguous BF16 features per K coordinate, so
    K16 advances its descriptor by 2048 bytes (128 units).
    """
    desc = (1 << 27) | (((rows + 7) >> 3) << 17) | (1 << 10) | (1 << 7) | (1 << 4)
    if source is Bf16Operand.SMEM_MN:
        desc |= 1 << 15
    tmem = source is Bf16Operand.TMEM
    bits, operand = (32, "[a]") if tmem else (64, "a")
    asm = [
        f".reg .pred leader, add; .reg .b{bits} a; .reg .b64 b;",
        "elect.sync _|leader, -1; setp.ne.u32 add, $4, 0;",
    ]
    for d in range(4):
        asm.extend(
            (
                f"add.u{bits} a, $0, {d * source.step}; add.u64 b, $1, {d * 2};",
                f"@leader tcgen05.mma.cta_group::1.kind::f16 [$2], {operand}, b, $3, add;",
                "mov.pred add, 1;",
            )
        )
    args = (a, b, acc, Int32(desc), Int32(accumulate))
    llvm.inline_asm(
        None,
        [v.ir_value(loc=loc, ip=ip) for v in args],
        "{\n" + "\n".join(asm) + "\n}",
        "r,l,r,r,r" if tmem else "l,l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _destination(tensors, index, align: cutlass.Constexpr):
    """Select a compact output or scalar postscale for one CTA's feature range."""
    ptr = tensors[0].iterator.toint()
    width = Int32(tensors[0].shape[-1])
    for i in cutlass.range_constexpr(1, len(tensors)):
        ptr = cutlass.select_(index == i, tensors[i].iterator.toint(), ptr)
        width = cutlass.select_(index == i, Int32(tensors[i].shape[-1]), width)
    layout = tensors[0].layout
    if cutlass.const_expr(cute.rank(tensors[0]) == 2):
        layout = cute.make_layout((tensors[0].shape[0], width), stride=(width, 1))
    return cute.make_tensor(
        cute.make_ptr(tensors[0].element_type, ptr, cute.AddressSpace.gmem, assumed_align=align),
        layout,
    )


@cute.jit
def silu_bf16(x):
    """Round SiLU to BF16 before the BF16 multiply, as in prefill_rows.Gate.

    Equality with Gate depends on the device's ex2.approx and rcp.approx.
    All BF16 inputs matched on GB300. Peak error vs FP64 was 0.789 ULP
    outside the FP32 exp overflow tail. At 16 inputs from -96.5 to -89
    both return -0, more than one ULP off but below 2e-37 absolute error.
    """
    x = Float32(x)
    # Keep the reciprocal normal even for exp(88.5). Undo the scale
    # before multiplying by x to avoid overflowing large positive inputs.
    e = cute.math.exp(-x, fastmath=True)
    return BFloat16(x * (0.25 * cute.arch.rcp_approx(0.25 + 0.25 * e)))


class Store:
    """Drain FP32 in groups of eight tokens, scale and round each product once."""

    arity = 1
    warps = 4
    fragments = 1
    suffix = ""
    fixed_rows = None
    finish = RoleConfig(range(warps), 72)

    @cute.jit
    def drain(self, part, src, shape: cutlass.Constexpr, col, scale):
        values = cute.make_rmem_tensor(shape, Float32)
        tile = cute.make_tensor(src.iterator + col, src.layout)
        cute.copy(part, part.partition_S(tile), values)
        raw = cute.make_rmem_tensor(shape, BFloat16)
        raw.store((values.load() * scale).to(BFloat16))
        return raw

    @cute.jit
    def finish_fragment(self, p, raw, col, tid, held, product: cutlass.Constexpr):
        if cutlass.const_expr(product + 1 < self.arity):
            held.store(raw.load().reshape((8,)))
            return
        if cutlass.const_expr(self.arity > 1):
            self.combine(raw, held)
        for i in cutlass.range_constexpr(8):
            if col + i < p.rows:
                p.out[p.start + col + i, p.tile * M + tid] = raw[i]

    @cute.jit
    def run(self, p, acc, tmem, me, rows: cutlass.Constexpr):
        layout = cute.make_layout((M, 8), stride=(1 << 16, 1))
        src = cute.make_tensor(tmem.ptr("Acc"), layout)
        load = tcgen05.Ld32x32bOp(tcgen05.Repetition.x8)
        tid = me.tid % M if cutlass.const_expr(self.warps > 4) else me.tid
        part = tcgen05.make_tmem_copy(cute.make_copy_atom(load, Float32), src).get_slice(tid)
        shape = part.partition_D(cute.make_identity_tensor(src.shape)).shape
        # Stream one fragment at a time, or cover the whole strip in one
        # sweep if fragments have to survive the accumulator release.
        width = 8 * self.fragments * (self.warps // 4)
        end = rows if cutlass.const_expr(width == rows) else p.rows
        first = (me.warp // 4) * (8 * self.fragments) if cutlass.const_expr(self.warps > 4) else 0
        held = cute.make_rmem_tensor((8, self.fragments), BFloat16)
        held.fill(0.0)
        for product in cutlass.range_constexpr(self.arity):
            scale = (
                p.scales[product][0] if cutlass.const_expr(p.scales is not None) else Float32(1.0)
            )
            with acc.consume() as stage:
                for base in cutlass.range(0, end, width, unroll=4):
                    for j in cutlass.range_constexpr(self.fragments):
                        col = base + first + j * 8
                        if cutlass.const_expr(self.fragments == 1) or col < p.rows:
                            raw = self.drain(part, src, shape, stage.index * rows + col, scale)
                            self.finish_fragment(p, raw, col, tid, held[None, j], product)
            if cutlass.const_expr(product + 1 < self.arity):
                self.transform(held)
        return acc


class SwiGLU(Store):
    """Keep the gate in registers and activate it after releasing its TMEM stage."""

    arity = 2
    warps = 16
    fragments = 8
    suffix = "_swiglu"
    fixed_rows = 8 * fragments * (warps // 4)
    finish = RoleConfig(range(warps), 88)

    @cute.jit
    def transform(self, held):
        for j in cutlass.range_constexpr(self.fragments):
            for i in cutlass.range_constexpr(8):
                held[i, j] = silu_bf16(held[i, j])

    @cute.jit
    def combine(self, raw, gate):
        raw.store(raw.load() * gate.load().reshape(raw.shape))


class Pipeline(WarpSpecialized):
    """One token strip with source-specific operands and producer roles.

    Declaration order determines the SMEM, barrier and TMEM offsets. The source
    declares all its buffers, channels and regions first, then B, then Acc.
    Each B stage stores 128 bytes per row, whatever the operand precision.

    A source defines its description and source key, fake_weights(n),
    weight_tma for the operand tuple, weight_views, weight_storage,
    load_panel and any extra producer roles. Use epilogues and
    supports_fanout to exclude unsupported combinations at bind time
    (W4A16 pairs and native FP4 fan-out).
    Multi-plane inputs also need fake_inputs and input_tma. BF16 products
    supply operand and a_address to token_mma; native products override
    mma for the scale dependency. All hand one FP32 ring to the epilogue.
    """

    x_stages: int
    strip_first = False
    fixed_rows = None
    panel_k = K
    weight_k = K
    x_dtype = BFloat16
    x_planes = 1
    has_scale = False
    supports_fanout = True
    epilogues = (Store, SwiGLU)

    def __init__(self, widths: tuple[int, ...], k: int, epilogue: type[Store] = Store):
        if not widths or not all(valid_tiles(n, k) for n in widths):
            raise ValueError("expected whole Glimmer projection tiles")
        if epilogue not in self.epilogues:
            raise ValueError(f"{self.source} does not support {epilogue.__name__}")
        if len(widths) > 1 and (not self.supports_fanout or epilogue.arity != 1):
            raise ValueError("this Glimmer projection does not support fan-out")
        self.widths, self.k = widths, k
        self.n = n = sum(widths)
        self.epilogue = epilogue()
        self.roles = {"finish": epilogue.finish}
        if epilogue.warps > Store.warps:
            # For the wide paired drain, group strips of the same feature
            # tile together so neighboring CTAs reuse both weight panels.
            self.strip_first = True
            self.roles.update(self.producer_roles(epilogue.warps))
        # K and V have only two (target) or eight (assistant) feature tiles.
        # Shorter strips spread them across more SMs without extra waves.
        self.rows = (
            self.fixed_rows
            or epilogue.fixed_rows
            or (64 if n == 256 else 128 if n == 1024 else 256)
        )
        self.tile = (M, self.rows, self.panel_k)
        self.slots = tma_slot_rows(self.x_planes, self.rows, n // M)
        self.smem_plan = SmemPlan()
        self.tmem_plan = TmemPlan()
        self.weight_storage()
        b = self.smem_plan.buffer("B", self.x_dtype, align=1024)
        self.b = Ring(self.x_stages, Tma(self.rows * 128), Umma, buffer={"B": b})
        available = TMEM_COLS - self.tmem_plan.used_cols
        stages = min(self.epilogue.arity, available // self.rows)
        assert stages >= 1
        self.acc = Ring(stages, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan.region("Acc", self.rows, stages)

    def producer_roles(self, start: int) -> dict[str, RoleConfig]:
        """Move the default producer warpgroup behind a wider drain."""
        return {
            "load_weights": RoleConfig(start, 56),
            "load_x": RoleConfig(start + 1, 56),
            "mma": RoleConfig(start + 2, 56),
        }

    def get_name(self) -> str:
        suffix = self.epilogue.suffix
        if len(self.widths) > 1:
            suffix = "_fanout_" + "_".join(map(str, self.widths))
        return f"glimmer_prefill_{self.source}_{self.n}_{self.k}{suffix}"

    @role(warps=5, regs=56)
    @cute.jit
    def load_x(self, p, *, b: Producer):
        # Only the first strip can need a private descriptor (live < rows).
        # Use the global key: local tile zero repeats in every output range.
        (desc,) = segment_descriptors((p.x[0],), p.start + p.rows, p.key)
        b = b.views(B=p.box)
        for _ in cutlass.range_constexpr(self.epilogue.arity):
            for k in cutlass.range(self.k // self.panel_k, unroll=1):
                with b.produce() as h:
                    ragged_load(p.x[0], h.view("B"), (p.start, p.rows), (k,), h.barrier, desc)
        return b

    @cute.jit
    def load_panels(self, p, producer):
        for i in cutlass.range_constexpr(len(self.widths)):
            if cutlass.const_expr(len(self.widths) == 1) or p.index == i:
                for j in cutlass.range_constexpr(self.epilogue.arity):
                    weight = p.weights[i * self.epilogue.arity + j]
                    for k in cutlass.range(self.k // self.weight_k, unroll=1):
                        with producer.produce() as h:
                            self.load_panel(h, weight, p.tile, k)
        return producer

    @cute.jit
    def weight_consumer(self, p, a):
        return a

    @cute.jit
    def issue(self, p, w, x, tmem, dst, k):
        weight = self.a_address(w, tmem)
        inputs = x.view("B", None, None, 0, read=True, by="umma")
        issue_panel(
            weight,
            tcgen05.smem_descriptor_to_int(inputs.iterator),
            dst,
            p.rows,
            k != 0,
            self.operand,
        )

    @role(warps=6, regs=56)
    @cute.jit
    def mma(self, p, *, a: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        base = tmem.ptr("Acc")
        a = self.weight_consumer(p, a)
        b = b.views(B=p.fragment)
        for _ in cutlass.range_constexpr(self.epilogue.arity):
            with acc.produce() as stage:
                dst = (base + stage.index * self.rows).toint()
                for k in cutlass.range(self.k // self.panel_k, unroll=1):
                    with a.consume() as w, b.consume() as x:
                        self.issue(p, w, x, tmem, dst, k)
        return a, b, acc

    @role(warps=Store.finish.warps, regs=Store.finish.regs)
    @cute.jit
    def finish(self, p, *, acc: Consumer, tmem: Tmem, me: Local):
        return self.epilogue.run(p, acc, tmem, me, self.rows)

    def order(self, tile, strip):
        return (strip, tile) if self.strip_first else (tile, strip)

    @cute.kernel
    def kernel(self, mma, weights, x, b_layout, scales, live, out):
        x_idx, y_idx, _ = cute.arch.block_idx()
        key, strip = self.order(x_idx, y_idx)
        start, rows = live_strip(live, out[0], strip, self.rows)
        if rows > 0:
            index, tile = Int32(0), key
            dest, factors = out[0], scales
            if cutlass.const_expr(len(self.widths) > 1):
                for i in cutlass.range_constexpr(1, len(self.widths)):
                    left = sum(self.widths[:i]) // M
                    tile = cutlass.select_(key >= left, key - left, tile)
                    index = cutlass.select_(key >= left, Int32(i), index)
                dest = _destination(out, index, 16)
                if cutlass.const_expr(scales is not None):
                    factors = (_destination(scales, index, 4),)
            # Only global sources differ; all ranges reuse the same CTA storage.
            layouts = self.weight_layouts(mma, weights[0])
            layouts["B"] = b_layout
            self.begin_roles(layouts=layouts)
            b = self.buffer("B")
            self.run_roles(
                SimpleNamespace(
                    key=key,
                    index=index,
                    tile=tile,
                    start=start,
                    rows=rows,
                    weights=tuple(self.weight_views(mma, w) for w in weights),
                    x=x,
                    box=_storage_box(b, self.rows, self.b.n),
                    fragment=StageView(mma.make_fragment_B(b), axis=3),
                    scales=factors,
                    out=dest,
                )
            )

    def fake_inputs(self, rows):
        return make_fake_compact_tensor(BFloat16, (rows, self.k))

    @cute.jit
    def input_tma(self, op, x, slots):
        return (activation_tma(op, x, slots, self.rows, self.n // M),)

    @cute.jit
    def __call__(self, x, operands, live, slots, out, stream: cuda.CUstream):
        mma = self.token_mma()
        b_layout = sm100.make_smem_layout_b(mma, self.tile, self.x_dtype, self.b.n)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        inputs = self.input_tma(op, x, slots)
        assert len(inputs) == self.x_planes
        weights = tuple(self.weight_tma(mma, op, w) for w in operands)
        scales = tuple(w[-1] for w in operands) if cutlass.const_expr(self.has_scale) else None
        grid = (*self.order(self.n // M, CAPACITY // self.rows), 1)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(mma, weights, inputs, b_layout, scales, live, out).launch(
            **self.launch_config(grid=grid), stream=stream
        )


class Nvfp4(Pipeline):
    """The same checkpoint ABI feeds both native and BF16-product kernels."""

    x_stages = 4
    weight_k = 256
    has_scale = True

    @cute.jit
    def weight_tma(self, mma, op, weight):
        w, scales, _ = weight
        return cpasync.make_tiled_tma_atom(op, w, panel(M), CODES), tma_atom(scales, SCALES)

    def weight_views(self, mma, weights):
        codes, scales = weights
        return SimpleNamespace(codes=codes, scales=scales)

    def fake_weights(self, n):
        return (
            make_fake_compact_tensor(BFloat16, (n, self.k // 4)),
            make_fake_compact_tensor(Uint8, (n, self.k // 16)),
            make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        )


class Gemm(Nvfp4):
    """Expand each NVFP4 tile into four BF16 panels in a round-robin TMEM ring."""

    description = "NVFP4 (BF16 products)"
    source = "nvfp4"
    # Decode starts at warps 8-11, inside the 16 warps of a paired drain.
    epilogues = (Store,)
    operand = Bf16Operand.TMEM

    def weight_storage(self) -> None:
        codes = self.smem_plan.buffer("Codes", BFloat16, align=1024)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        self.raw = Ring(
            5,
            Tma(M * (CODES[1] * 2 + SCALES[1])),
            Warps,
            buffer={"Codes": codes, "Scales": scales},
        )
        self.a = Ring(
            8, Warps, Umma, producer_sharing=Sharing.ROUND_ROBIN, commit_fence="tmem_store"
        )
        self.tmem_plan.region("Decoded", K // 2, self.a.n)

    @role(warps=4, regs=56)
    @cute.jit
    def load_weights(self, p, *, raw: Producer):
        return self.load_panels(p, raw)

    @cute.jit
    def load_panel(self, h, weight, tile, k):
        wa, wt = weight.codes
        sa, st = weight.scales
        wd, wg = tma_partition(wa, h.data["Codes"], wt, CODES)
        sd, sg = tma_partition(sa, h.data["Scales"], st, SCALES)
        cute.copy(wa, wg[None, tile, k], wd, tma_bar_ptr=h.barrier)
        cute.copy(sa, sg[None, tile, k], sd, tma_bar_ptr=h.barrier)

    @role(warps=DECODE_GROUPS, regs=88, shared_body=True)
    @cute.jit
    def decode(self, p, *, raw: Consumer, a: Producer, me: Local, group: Instance, tmem: Tmem):
        layout = cute.make_layout((M, K // 2, self.a.n), stride=(1 << 16, 1, K // 2))
        target = cute.make_tensor(tmem.ptr("Decoded"), layout)
        store = tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE)
        copy = tcgen05.make_tmem_copy(cute.make_copy_atom(store, Float32), target[None, None, 0])
        part = copy.get_slice(me.tid)
        shape = part.partition_S(cute.make_identity_tensor((M, K // 2))).shape
        for _ in cutlass.range(self.epilogue.arity * self.k // self.weight_k, unroll=1):
            with raw.consume() as packed:
                row = packed.data["Codes"][me.tid, None]
                words = [
                    cute.recast_tensor(load_frag(row, group * 16 + offset, 8), Int32)
                    for offset in (0, 8)
                ]
                scales = cute.recast_tensor(packed.data["Scales"][me.tid, None], Int32)
                sf = scales[group]
            regs = nvfp4_k64(words, sf, shape)
            with a.produce() as ready:
                dst = target[None, None, ready.index]
                cute.copy(copy, cute.recast_tensor(regs, Float32), part.partition_D(dst))
        return raw, a

    @cute.jit
    def a_address(self, w, tmem):
        return (tmem.ptr("Decoded") + w.index * (K // 2)).toint()

    @cute.jit
    def weight_layouts(self, mma, weights):
        return {
            "Codes": panel(M, self.raw.n),
            "Scales": _scale_layout(M, self.raw.n),
        }

    @cute.jit
    def token_mma(self):
        return token_mma(M, self.rows, tcgen05.OperandSource.TMEM)


@cute.jit
def _scale_words(src, lane):
    """Gather a lane's [row group, K64] scale words for a replicated TMEM row.

    For each K64, adjacent columns hold the four scale bytes of row
    lane + 32*g, for g in [0, 4) (weights) or [0, 8) (activations).
    Load the four K64 words of each row together, then transpose in registers.
    """
    groups = cute.size(src, mode=[0]) // 32
    regs = cute.make_rmem_tensor((groups, 4), Int32)
    for g in cutlass.range_constexpr(groups):
        row = load_frag(cute.recast_tensor(src[lane + 32 * g, None], Int32), 0, 4)
        for d in cutlass.range_constexpr(4):
            regs[g, d] = row[d]
    return regs


@cute.jit
def _store_scales(words, dst, tid):
    cols = cute.size(words)
    layout = cute.make_layout((M, cols), stride=(1 << 16, 1))
    target = cute.make_tensor(cute.recast_ptr(dst, dtype=Int32), layout)
    store = tcgen05.St32x32bOp(tcgen05.Repetition(cols), tcgen05.Unpack.NONE)
    part = tcgen05.make_tmem_copy(cute.make_copy_atom(store, Int32), target).get_slice(tid)
    shape = part.partition_S(cute.make_identity_tensor(target.shape)).shape
    src = cute.make_tensor(words.iterator, cute.make_layout(shape))
    cute.copy(part, src, part.partition_D(target))


class NativeGemm(Nvfp4):
    """W4A4 with one K256 panel of codes and scales per ring step."""

    description = "native FP4 (unsigned-scale W4A4)"
    source = "w4a4"
    supports_fanout = False
    panel_k = 256
    x_dtype = Float4E2M1FN
    x_planes = 2
    fixed_rows = 256

    def producer_roles(self, start: int) -> dict[str, RoleConfig]:
        return {
            **super().producer_roles(start),
            "load_scales": RoleConfig(start + 3, 56),
            "transpose_scales": RoleConfig(range(start + 4, start + 8), 72),
        }

    def weight_storage(self) -> None:
        a = self.smem_plan.buffer("A", Float4E2M1FN, align=1024)
        sa = self.smem_plan.buffer("SA", Uint8, align=128)
        sb = self.smem_plan.buffer("SB", Uint8, align=128)
        self.a = Ring(4, Tma(M * 128), Umma, buffer={"A": a})
        self.raw = Ring(4, Tma((M + self.rows) * 16), Warps, buffer={"SA": sa, "SB": sb})
        self.prepared = Ring(4, Warps, Umma, commit_fence="tmem_store")
        self.tmem_plan.region("SA", 16, self.prepared.n).region("SB", 32, self.prepared.n)

    def fake_inputs(self, rows):
        return (
            make_fake_compact_tensor(BFloat16, (rows, self.k // 4)),
            make_fake_compact_tensor(Uint8, (rows, self.k // 16)),
        )

    @role(warps=4, regs=56)
    @cute.jit
    def load_weights(self, p, *, a: Producer):
        return self.load_panels(p, a.views(A=p.weights[0].box))

    @cute.jit
    def load_panel(self, h, weight, tile, k):
        wa, wt = weight.codes
        wd, wg = tma_partition(wa, h.view("A"), wt, CODES)
        cute.copy(wa, wg[None, tile, k], wd, tma_bar_ptr=h.barrier)

    @role(warps=7, regs=56)
    @cute.jit
    def load_scales(self, p, *, raw: Producer):
        (desc,) = segment_descriptors((p.x[1],), p.start + p.rows, p.key)
        for i in cutlass.range_constexpr(self.epilogue.arity):
            sa, st = p.weights[i].scales
            for k in cutlass.range(self.k // self.panel_k, unroll=1):
                with raw.produce() as h:
                    sd, sg = tma_partition(sa, h.data["SA"], st, SCALES)
                    cute.copy(sa, sg[None, p.tile, k], sd, tma_bar_ptr=h.barrier)
                    ragged_load(p.x[1], h.data["SB"], (p.start, p.rows), (k,), h.barrier, desc)
        return raw

    @role(warps=range(8, 12), regs=112)
    @cute.jit
    def transpose_scales(self, p, *, raw: Consumer, prepared: Producer, tmem: Tmem, me: Local):
        for _ in cutlass.range(self.epilogue.arity * self.k // self.panel_k, unroll=1):
            with raw.consume() as h:
                weights = _scale_words(h.data["SA"], me.lane)
                inputs = _scale_words(h.data["SB"], me.lane)
            with prepared.produce() as dst:
                _store_scales(weights, tmem.ptr("SA") + 16 * dst.index, me.tid)
                _store_scales(inputs, tmem.ptr("SB") + 32 * dst.index, me.tid)
        return raw, prepared

    # Warpdrive needs the scale dependency in the role's static signature.
    @role(warps=6, regs=56)
    @cute.jit
    def mma(self, p, *, a: Consumer, b: Consumer, prepared: Consumer, acc: Producer, tmem: Tmem):
        base = tmem.ptr("Acc")
        a, b = a.views(A=p.weights[0].fragment), b.views(B=p.fragment)
        for _ in cutlass.range_constexpr(self.epilogue.arity):
            with acc.produce() as stage:
                ptr = base + stage.index * self.rows
                dest = cute.make_tensor(ptr, p.weights[0].acc_layout)
                for k in cutlass.range(self.k // self.panel_k, unroll=1):
                    with a.consume() as w, b.consume() as x, prepared.consume() as s:
                        self.issue(p, w, x, tmem, dest, k, s)
        return a, b, prepared, acc

    @cute.jit
    def issue(self, p, w, x, tmem, dest, k, s):
        sa = tmem.ptr("SA") + s.index * 16
        sb = tmem.ptr("SB") + s.index * 32
        for d in cutlass.range_constexpr(4):
            issue = p.weights[0].mma.with_()
            issue.set(tcgen05.Field.ACCUMULATE, (k != 0) | (d != 0))
            issue.set(tcgen05.Field.SFA, cute.recast_ptr(sa + d * 4, dtype=Float8E4M3FN))
            issue.set(tcgen05.Field.SFB, cute.recast_ptr(sb + d * 8, dtype=Float8E4M3FN))
            cute.gemm(
                issue,
                dest,
                w.view("A", None, None, d, read=True, by="umma"),
                x.view("B", None, None, d, read=True, by="umma"),
                dest,
            )

    @cute.jit
    def weight_layouts(self, mma, weights):
        return {
            "A": sm100.make_smem_layout_a(mma, self.tile, Float4E2M1FN, self.a.n),
            "SA": _scale_layout(M, self.raw.n),
            "SB": _scale_layout(self.rows, self.raw.n),
        }

    def weight_views(self, mma, weights):
        views = super().weight_views(mma, weights)
        a = self.buffer("A")
        views.box = _storage_box(a, M, self.a.n)
        views.fragment = _a_fragment(mma, a)
        views.acc_layout = mma.make_fragment_C(mma.partition_shape_C((M, self.rows))).layout
        views.mma = mma
        return views

    @cute.jit
    def token_mma(self):
        return cute.make_tiled_mma(
            tcgen05.MmaMXF4NVF4Op(
                Float8E4M3FN, (M, self.rows, 64), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM
            )
        )

    @cute.jit
    def input_tma(self, op, x, slots):
        inputs = activation_tma(op, x[0], slots, self.rows, self.n // M)
        scale_box = _scale_layout(self.rows)
        x_scales = make_ragged_tma(op, x[1], scale_box, slots, self.n // M, index=1)
        return inputs, x_scales


class _DenseTma(NamedTuple):
    atom: cute.CopyAtom
    tiles: cute.Tensor
    layout: cute.ComposedLayout


class Dense(Pipeline):
    """Read BF16 from decode's MN-major target panels or a row-major matrix."""

    description = "BF16 weights"
    # Neighboring CTAs reuse the larger BF16 panels across token strips.
    strip_first = True
    # A and X stages by strip height. Keep both rings within 208 KiB.
    stages: ClassVar = {256: (5, 4), 128: (7, 6), 64: (8, 8)}

    @property
    def x_stages(self) -> int:
        return self.stages[self.rows][1]

    def __init__(
        self, widths: tuple[int, ...], k: int, packed: bool, epilogue: type[Store] = Store
    ):
        self.packed = packed
        self.source = "bf16_packed" if packed else "bf16_plain"
        self.operand = Bf16Operand.SMEM_MN if packed else Bf16Operand.SMEM_K
        super().__init__(widths, k, epilogue)

    def weight_storage(self) -> None:
        aw, _ = self.stages[self.rows]
        a = self.smem_plan.buffer("A", BFloat16, align=1024)
        self.a = Ring(aw, Tma(M * K * 2), Umma, buffer={"A": a})

    @role(warps=4, regs=56)
    @cute.jit
    def load_weights(self, p, *, a: Producer):
        return self.load_panels(p, a.views(A=p.weights[0].dest))

    @cute.jit
    def load_panel(self, h, weight, tile, k):
        cute.copy(weight.atom, weight.tiles[None, tile, k], h.view("A"), tma_bar_ptr=h.barrier)

    @cute.jit
    def weight_consumer(self, p, a):
        return a.views(A=p.weights[0].fragment)

    @cute.jit
    def a_address(self, w, tmem):
        av = w.view("A", None, None, 0, read=True, by="umma")
        return tcgen05.smem_descriptor_to_int(av.iterator)

    @cute.jit
    def weight_layouts(self, mma, weights):
        return {"A": weights.layout}

    @cute.jit
    def weight_views(self, mma, weights):
        a = self.buffer("A")
        ga = cute.local_tile(weights.tiles, self.tile, (None, None, None), proj=(1, None, 1))
        dest, tiles = tma_partition_tiles(weights.atom, a, mma.get_slice(0).partition_A(ga))
        return SimpleNamespace(
            atom=weights.atom,
            dest=StageView(dest, axis=1),
            tiles=tiles,
            fragment=_a_fragment(mma, a),
        )

    @cute.jit
    def token_mma(self):
        major = OperandMajorMode.MN if self.packed else OperandMajorMode.K
        return token_mma(M, self.rows, tcgen05.OperandSource.SMEM, major)

    @cute.jit
    def weight_tma(self, mma, op, operands):
        (w,) = operands
        al = sm100.make_smem_layout_a(mma, self.tile, BFloat16, self.a.n)
        # issue_panel advances the shared descriptor in 16-byte units per K16.
        assert al.outer.stride[2] == self.operand.step * 8
        weight = w
        if cutlass.const_expr(self.packed):
            # Logical (N, K) over packing.pack_projection's [K/256, N/64, 256, 64].
            layout = cute.make_layout(
                ((64, w.shape[0] // 64), (256, self.k // 256)),
                stride=((1, 64 * 256), (64, 256 * w.shape[0])),
            )
            weight = cute.make_tensor(w.iterator, layout)
        atom, tiles = cute.nvgpu.make_tiled_tma_atom_A(
            op, weight, cute.select(al, mode=[0, 1, 2]), self.tile, mma
        )
        return _DenseTma(atom, tiles, al)

    def fake_weights(self, n):
        return (make_fake_compact_tensor(BFloat16, (n, self.k)),)


@jit_cache
def compile_gemm(op: Pipeline, gpu_arch: str):
    rows = cute.sym_int()
    return compile_tvm_ffi(
        op,
        op.fake_inputs(rows),
        tuple(op.fake_weights(n) for n in op.widths for _ in range(op.epilogue.arity)),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        make_fake_tma_slots(),
        tuple(make_fake_compact_tensor(BFloat16, (rows, n)) for n in op.widths),
        gpu_arch=gpu_arch,
    )


class Activations(WarpSpecialized):
    """Quantize each live block once, not once per output-feature tile."""

    def __init__(self, native: bool = False, *, swiglu: bool = False):
        self.native = native
        self.swiglu = swiglu
        # At full capacity the native grid gives each thread 3-4 gate/up
        # blocks or 9-10 down blocks. Keep the original QDQ launch intact.
        self.ctas = 2048 if native or swiglu else 512

    def get_name(self) -> str:
        if self.swiglu:
            return "glimmer_prefill_swiglu_qdq"
        return (
            "glimmer_prefill_w4a4_encode" if self.native else "glimmer_prefill_nvfp4_activations"
        )

    @role(warps=range(4))
    @cute.jit
    def quantize(self, p, *, me: Local):
        start = cute.arch.block_idx()[0] * 128 + me.tid
        # A replay can change live without changing the captured activation shape.
        if cutlass.const_expr(self.swiglu):
            src, up = p.x
        else:
            src, up = p.x, None
        count = cutlass.min(p.live[0], src.shape[0]) * (src.shape[1] // 16)
        scale = layer_quant._nvfp4_global_scale(p.scale)
        flat = cute.make_layout(cute.size(src))
        x = cute.make_tensor(src.iterator, flat)
        if cutlass.const_expr(self.native):
            storage, scales = p.out
            out = cute.make_tensor(
                cute.recast_ptr(storage.iterator, dtype=Uint8),
                cute.make_layout(cute.size(storage) * 2),
            )
            blocks = cute.make_tensor(scales.iterator, cute.make_layout(cute.size(scales)))
        else:
            out = cute.make_tensor(p.out.iterator, flat)
            blocks = None
        for block in cutlass.range(start, count, 128 * self.ctas, unroll=1):
            # ModelOpt's scaled < 0 sign test treats an input -0 as +0.
            values = load_frag(x, block * 16, 16)
            if cutlass.const_expr(self.swiglu):
                # Match Gate: round SiLU and then the product before finding the block max.
                other = load_frag(cute.make_tensor(up.iterator, flat), block * 16, 16)
                g = values.load().to(Float32)
                activation = (g / (1.0 + cute.math.exp(-g))).to(BFloat16)
                values.store(activation * other.load())
            values.store(values.load() + BFloat16(0.0))
            words = cute.recast_tensor(values, Int32)
            encoded = layer_quant.quantize_nvfp4_block(
                cute.local_tile(words, (4,), (0,)),
                cute.local_tile(words, (4,), (1,)),
                scale,
                packed=self.native,
            )
            if cutlass.const_expr(self.native):
                codes, sf = encoded
                packed = cute.make_rmem_tensor(8, Uint8)
                for i in cutlass.range_constexpr(8):
                    packed[i] = Uint8(codes[i])
                cute.autovec_copy(packed, cute.local_tile(out, (8,), (block,)))
                blocks[block] = sf
            else:
                lo, hi = encoded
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
    if op.native:
        out = (
            make_fake_compact_tensor(BFloat16, (shape[0], cute.sym_int(divisibility=64))),
            make_fake_compact_tensor(Uint8, (shape[0], cute.sym_int(divisibility=16))),
        )
    else:
        out = make_fake_compact_tensor(BFloat16, shape)
    x = make_fake_compact_tensor(BFloat16, shape)
    return compile_tvm_ffi(
        op,
        (x, x) if op.swiglu else x,
        make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        out,
        gpu_arch=gpu_arch,
    )


def valid_tiles(n: int, k: int) -> bool:
    """Whole TMA boxes with int32 offsets for weights, activations and output."""
    return (
        min(n, k) > 0 and n % M == k % 256 == 0 and max(n * k, n * CAPACITY, k * CAPACITY) < 2**31
    )


def eligible_shape(weight: modelopt.Projection, device: torch.device) -> tuple[int, int] | None:
    """The logical N, K if every TMA plane meets the kernel's storage contract."""
    if isinstance(weight, modelopt.NVFP4):
        n, pairs = weight.weight.shape
        k = pairs * 2
        planes = weight.weight, weight.weight_scale
    elif isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
        match weight.shape:
            case n, k:
                pass
            case tiles_k, tiles_n, 256, 64:
                n, k = tiles_n * 64, tiles_k * 256
            case _:
                return None
        planes = (weight,)
    else:
        return None
    if not valid_tiles(n, k) or any(
        t.device != device or not t.is_contiguous() or t.data_ptr() % 16 for t in planes
    ):
        return None
    return n, k


def _native_scales(weights: list[modelopt.NVFP4]) -> dict[modelopt.NVFP4, float]:
    """Read the input scales once at load, excluding signed E4M3 weight planes.

    Block16 reads unsigned scales. A sign bit, including -0, requires BF16
    products instead. Zero is not a valid ModelOpt input scale, so it can
    mark an ineligible matrix in the same device-to-host transfer.
    """
    if not weights:
        return {}
    inputs = torch.stack([w.input_scale for w in weights])
    minima = torch.stack([w.weight_scale.view(torch.int8).amin() for w in weights])
    scales = torch.where(minima < 0, 0.0, inputs).tolist()
    return {w: scale for w, scale in zip(weights, scales, strict=True) if scale > 0}


@dataclass(frozen=True)
class Group:
    """One input preparation, an operand tuple per product, and one grid of outputs."""

    op: Pipeline
    operands: tuple[tuple[torch.Tensor, ...], ...]
    outputs: tuple[modelopt.Projection, ...]
    act: torch.Tensor | None = None
    encoder: Activations | None = None


def plan(
    weight: torch.Tensor | modelopt.NVFP4,
    shape: tuple[int, int],
    native_scales: dict[modelopt.NVFP4, float],
) -> Group:
    """Bind a kernel, its weight views and any activation encoder once at load."""
    n, k = shape
    if isinstance(weight, torch.Tensor):
        op = Dense.get_or_build((n,), k, weight.ndim == 4, **STRICT_CHECKS)
        # This view carries storage only. Dense restores the packed strides for TMA.
        return Group(op, ((weight.view(n, k),),), (weight,))
    native = weight in native_scales
    kernel = NativeGemm if native else Gemm
    op = kernel.get_or_build((n,), k, **STRICT_CHECKS)
    scale = weight.weight_scale_2
    act = weight.input_scale
    encoder = None
    if act is not None:
        scale = scale * act
        act = act.view(1)
        encoder = Activations.get_or_build(native=native, **STRICT_CHECKS)
    operands = (
        weight.weight.view(torch.bfloat16),
        weight.weight_scale.view(torch.uint8),
        scale.view(1),
    )
    return Group(op, (operands,), (weight,), act, encoder)


Operand = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Prepared:
    """Ready for MMA, not for linear: even a BF16 operand may already be quantized."""

    data: Operand


@dataclass(frozen=True)
class Buffers:
    """One chunk's projection destinations and serially reused activation storage."""

    outputs: dict[modelopt.Projection, torch.Tensor]
    encoded: dict[Activations, Operand]


class Projections:
    """A stream-ordered set of projections sharing one live count and TMA workspace.

    The caller sets ``live[0]`` on device before a chunk. Inputs may have up to
    CAPACITY rows. Only the live prefix of each fresh output is initialized.
    Ineligible weights are dropped at binding and use the reference projection.
    """

    def __init__(
        self,
        weights: Iterable[modelopt.Projection],
        live: torch.Tensor,
        layers: Iterable[ref.Layer] = (),
    ):
        if live.dtype != torch.int32 or live.shape != (1,):
            raise ValueError("expected one int32 live count")
        self.live = live
        hw = hardware(live.device)
        if not hw.tcgen05:
            raise ValueError("Glimmer prefill GEMM requires SM100 or SM103")
        self.arch = hw.gpu_arch
        singles = Counter(weights)
        eligible = {w: shape for w in singles if (shape := eligible_shape(w, live.device))}
        self.native_scales = _native_scales(
            [w for w in eligible if isinstance(w, modelopt.NVFP4) and w.input_scale is not None]
        )
        self.args = {w: plan(w, shape, self.native_scales) for w, shape in eligible.items()}
        self.groups: dict[tuple[modelopt.Projection, ...], Group] = {}
        self.fanouts = self.pairs = 0
        for layer in layers:
            inputs = layer.q, layer.k, layer.v, layer.gate
            if self._bind_group(inputs, Store):
                singles.subtract(inputs)
                self.fanouts += 1
            pair = layer.gate_proj, layer.up_proj
            if self._bind_group(pair, SwiGLU):
                singles.subtract(pair)
                self.pairs += 1
        # A tied weight can still be needed separately elsewhere in the schedule.
        self.launches = [m.op for w, m in self.args.items() if singles[w]]
        self.launches.extend(g.op for g in self.groups.values())
        slots = max((op.slots for op in self.launches), default=0)
        self.slots = new_tma_slots(slots, live.device)

    def _bind_group(self, weights: tuple[modelopt.Projection, ...], epilogue: type[Store]) -> bool:
        """Only like sources with the same input preparation can share a launch."""
        if any(w not in self.args for w in weights):
            return False
        matrices = [self.args[w] for w in weights]
        first = matrices[0].op
        if any(m.op.source != first.source or m.op.k != first.k for m in matrices):
            return False
        if epilogue not in first.epilogues or (epilogue is Store and not first.supports_fanout):
            return False
        if epilogue.arity > 1 and any(m.op.n != first.n for m in matrices):
            return False
        if any(m.encoder is not None for m in matrices):
            scale = self.native_scales.get(weights[0])
            if scale is None or any(self.native_scales.get(w) != scale for w in weights):
                return False
        # A combined output borrows the first product's plane (gate for SwiGLU).
        outputs = weights[:: epilogue.arity]
        widths = tuple(self.args[w].op.n for w in outputs)
        if isinstance(first, Dense):
            op = Dense.get_or_build(widths, first.k, first.packed, epilogue, **STRICT_CHECKS)
        else:
            op = type(first).get_or_build(widths, first.k, epilogue, **STRICT_CHECKS)
        self.groups[weights] = Group(
            op,
            tuple(m.operands[0] for m in matrices),
            outputs,
            matrices[0].act,
            matrices[0].encoder,
        )
        return True

    def kernels(self) -> list[tuple]:
        calls = [(compile_gemm, op, self.arch) for op in self.launches]
        calls.extend(
            (compile_activations, m.encoder, self.arch)
            for m in self.args.values()
            if m.encoder is not None
        )
        return list(dict.fromkeys(calls))

    def buffers(self, outputs: dict[modelopt.Projection, torch.Tensor]) -> Buffers:
        """Size scratch for the widest input each encoder can see."""
        widths: dict[Activations, int] = {}
        for weight, matrix in self.args.items():
            out = outputs[weight]
            if not (
                out.shape == (CAPACITY, matrix.op.n)
                and out.is_contiguous()
                and out.device == self.live.device
                and out.dtype == torch.bfloat16
                and out.data_ptr() % 16 == 0
            ):
                raise ValueError("invalid Glimmer projection destination")
            if (encoder := matrix.encoder) is not None:
                widths[encoder] = max(widths.get(encoder, 0), matrix.op.k)
        encoded = {}
        for encoder, width in widths.items():
            elements = CAPACITY * width
            empty = self.live.new_empty
            encoded[encoder] = (
                (
                    empty(elements // 4, dtype=torch.bfloat16),
                    empty(elements // 16, dtype=torch.uint8),
                )
                if encoder.native
                else empty(elements, dtype=torch.bfloat16)
            )
        return Buffers(outputs, encoded)

    def encode(self, x: torch.Tensor, matrix: Group, buffers: Buffers | None = None) -> Prepared:
        """Validate and prepare BF16 inputs or the (packed codes, scales) TMA views."""
        op = matrix.op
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
        if matrix.encoder is None:
            return Prepared(x)
        if buffers is not None:
            scratch = buffers.encoded[matrix.encoder]
            if isinstance(scratch, tuple):
                codes, scales = scratch
                quantized = (
                    codes[: x.numel() // 4].view(CAPACITY, -1),
                    scales[: x.numel() // 16].view(CAPACITY, -1),
                )
            else:
                quantized = scratch[: x.numel()].view_as(x)
        elif matrix.encoder.native:
            quantized = (
                x.new_empty((len(x), op.k // 4)),
                x.new_empty((len(x), op.k // 16), dtype=torch.uint8),
            )
        else:
            quantized = torch.empty_like(x)
        compile_activations(matrix.encoder, self.arch)(x, matrix.act, self.live, quantized)
        return Prepared(quantized)

    def project(
        self, x: Prepared, group: Group, buffers: Buffers | None = None
    ) -> tuple[torch.Tensor, ...]:
        data = x.data[0] if isinstance(x.data, tuple) else x.data
        if buffers is None:
            out = tuple(data.new_empty((len(data), n)) for n in group.op.widths)
        else:
            out = tuple(buffers.outputs[w] for w in group.outputs)
            if len(data) != CAPACITY or any(data.data_ptr() == t.data_ptr() for t in out):
                raise ValueError("expected distinct capacity-shaped projection input and output")
        compile_gemm(group.op, self.arch)(x.data, group.operands, self.live, self.slots, out)
        return out

    def linear(
        self, x: torch.Tensor, weight: modelopt.Projection, *, buffers: Buffers | None = None
    ) -> torch.Tensor:
        matrix = self.args.get(weight)
        if matrix is None:
            return ref.linear(x, weight)
        return self.project(self.encode(x, matrix, buffers), matrix, buffers)[0]

    def attention_inputs(
        self, x: torch.Tensor, layer: ref.Layer, *, buffers: Buffers | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = layer.q, layer.k, layer.v, layer.gate
        if group := self.groups.get(weights):
            return self.project(self.encode(x, group, buffers), group, buffers)
        return tuple(self.linear(x, w, buffers=buffers) for w in weights)

    def mlp(
        self,
        x: torch.Tensor,
        layer: ref.Layer,
        *,
        swiglu: ref.Activation,
        buffers: Buffers | None = None,
    ) -> torch.Tensor:
        weights = layer.gate_proj, layer.up_proj
        if group := self.groups.get(weights):
            (hidden,) = self.project(self.encode(x, group, buffers), group, buffers)
        else:
            gate, up = (self.linear(x, w, buffers=buffers) for w in weights)
            hidden = swiglu(gate, up)
        return self.linear(hidden, layer.down_proj, buffers=buffers)
