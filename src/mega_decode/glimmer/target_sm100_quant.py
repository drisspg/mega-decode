"""Weight-only NVFP4 for Glimmer's SM100 target.

Warp 11 loads two 64x256 panels in the original checkpoint layout. Each
128-byte code row consumes a full 16-byte scale row. Both four-warp groups
read the same raw stage, expanding disjoint halves to BF16 in tensor memory.
Warp 10 consumes their decoded slots in ascending K order. No decoded weight
leaves the CTA.

For gate/up each group takes K128 of both panels, interleaving their rows
in an M128 MMA. Elsewhere each group takes one K256 panel for M64 MMAs.
For Down, warp 8 fills a K512 activation stage independently of warp 9.
Warp 10 waits once for that stage, issuing two K256 weight slots in order
and releasing each as soon as its last MMA is issued.
"""

from typing import ClassVar

import cutlass
from attn_gym.warpdrive import (
    Consumer,
    Instance,
    Local,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    Tma,
    Tmem,
    Umma,
    Warps,
    role,
)
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from mega_decode.glimmer import layer_quant
from mega_decode.glimmer.target_sm100 import (
    DOWN_STEPS,
    FULL_CTAS,
    PROJECTIONS,
    K,
    M,
    Params,
    TargetKernel,
)
from mega_decode.megakernel.constants import EVICT_FIRST
from mega_decode.megakernel.formats import BF16
from mega_decode.megakernel.quant_gemv import nvfp4_k64
from mega_decode.megakernel.regmath import load_frag
from mega_decode.megakernel.ring import tma_atom, tma_partition
from mega_decode.megakernel.tc_mma import token_mma

CODES = (M, 2 * K // 4)  # Four packed weights per BF16 storage element.
SCALES = (M, 2 * K // 16)
STAGE_BYTES = 2 * M * (CODES[1] * 2 + SCALES[1])
DECODE_GROUPS = (range(12, 16), range(16, 20))


def code_layout(*modes):
    # Each lane reads K64. SW128 spreads adjacent rows over the shared banks.
    shape = (*CODES, *modes)
    layout = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)


class W4Target(TargetKernel):
    direct_stages = 6
    # Six multicast stages leave room for four 18 KiB packed stages on SM100.
    activation_stages = 6
    activation_wait = "spin"
    decoded_wait = "spin"
    warm = None
    roles: ClassVar[dict[str, RoleConfig]] = {
        "compute": RoleConfig(range(8), regs=152),
        "load_weights": RoleConfig(8, regs=64),
        "load_activations": RoleConfig(9, regs=64),
    }

    def __init__(
        self,
        eps: float,
        post_eps: float,
        scale: float,
        ctas: int = FULL_CTAS,
        packing: tuple[int, ...] = (),
        full: bool = False,
        kv: str = BF16,
        batch: int = 0,
        tree: bool = False,
    ):
        super().__init__(eps, post_eps, scale, ctas, packing, full, kv, batch, tree)
        codes = self.smem_plan.buffer("Codes", BFloat16, align=1024)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        self.raw = Ring(
            4,
            Tma(STAGE_BYTES),
            Warps,
            buffer={"Codes": codes, "Scales": scales},
        )
        self.decoded = Ring(
            2,
            Warps,
            Umma,
            producer_sharing=Sharing.ROUND_ROBIN,
            commit_fence="tmem_store",
            wait=self.decoded_wait,
        )
        self.tmem_plan.region("Decoded", K, self.decoded.n)
        self.indices = tuple(i for i, f in enumerate(packing) if layer_quant.is_w4(f))

    def raw_stages(self, i: int) -> int:
        # K256 of gate and up together, or K512 of one projection.
        stages, tail = divmod(self.steps[i], 2 if i == 5 else 4)
        assert tail == 0
        return stages

    def extra_layouts(self):
        return {
            "Codes": code_layout(2, self.raw.n),
            "Scales": cute.make_ordered_layout((*SCALES, 2, self.raw.n), order=(1, 0, 2, 3)),
        }

    def packed_operands(self, matrices, scales):
        op = cpasync.CopyBulkTensorTileG2SOp()
        return tuple(
            (
                cpasync.make_tiled_tma_atom(op, matrices[i], code_layout(), CODES),
                tma_atom(scales[i][0], SCALES),
            )
            for i in self.indices
        )

    def accumulator_layout(self, mma, shape):
        # M64 TMEM-source MMA requires the same datapaths for A and D.
        # Double-buffer in columns instead of flipping the 16-row half.
        return cute.append(
            mma.make_fragment_C(shape).layout, cute.make_layout(self.acc.n, stride=self.tile[1])
        )

    def tile_counts(self, i: int) -> tuple[int, ...]:
        # Specialize the number of gate/up pairs so the issue warp can
        # unroll the destination selection. Every role traverses the same work.
        return (2, 3) if i == 5 else (1,)

    def owns(self, tile, i: int, width: int):
        if i == 5:
            return self.waves.third(tile) == (width == 3)
        return tile < self.owners[i]

    @role(warps=11, regs=64)
    @cute.jit
    def load_packed(self, p: Params, *, raw: Producer):
        for i in PROJECTIONS:
            if cutlass.const_expr(i in self.indices):
                tile = self.first_tile(i)
                for width in self.tile_counts(i):
                    if self.owns(tile, i, width):
                        with self.trace_region("tile"):
                            raw = self.load_tile(p, raw, i, tile, width)
        return raw

    @cute.jit
    def load_tile(self, p: Params, raw, i: cutlass.Constexpr, tile, width: cutlass.Constexpr):
        for k in cutlass.range(self.raw_stages(i), unroll=1):
            for j in cutlass.range_constexpr(width):
                row = self.waves.tile(tile, j) if cutlass.const_expr(i == 5) else tile
                with raw.produce() as h:
                    for half in cutlass.range_constexpr(2):
                        projection = self.indices.index(i) + (half if i == 5 else 0)
                        panel = k if i == 5 else 2 * k + half
                        (wa, wt), (sa, st) = p.packed[projection]
                        wd, wg = tma_partition(wa, h.data["Codes"], wt, CODES)
                        sd, sg = tma_partition(sa, h.data["Scales"], st, SCALES)
                        cute.copy(
                            wa,
                            wg[None, row, panel],
                            wd[None, half],
                            tma_bar_ptr=h.barrier,
                            cache_policy=Int64(EVICT_FIRST),
                        )
                        cute.copy(sa, sg[None, row, panel], sd[None, half], tma_bar_ptr=h.barrier)
        return raw

    @role(warps=DECODE_GROUPS, regs=56, shared_body=True)
    @cute.jit
    def decode(
        self,
        p: Params,
        *,
        raw: Consumer,
        decoded: Producer,
        me: Local,
        group_id: Instance,
        tmem: Tmem,
    ):
        for i in PROJECTIONS:
            if cutlass.const_expr(i in self.indices):
                tile = self.first_tile(i)
                for width in self.tile_counts(i):
                    if self.owns(tile, i, width):
                        with self.trace_region("tile"):
                            raw, decoded = self.expand(raw, decoded, me, group_id, tmem, i, width)
        return raw, decoded

    @cute.jit
    def expand(
        self, raw, decoded, me: Local, group, tmem, i: cutlass.Constexpr, width: cutlass.Constexpr
    ):
        # A warp owns 32 TMEM rows. Half-warps either fill adjacent 16-row
        # stripes (gate/up) or the two K halves of the same 16 rows.
        if cutlass.const_expr(i == 5):
            layout = cute.make_layout((2 * M, K // 4), stride=(1 << 16, 1))
            store = tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE)
        else:
            layout = cute.make_layout(((16, 4), K // 2), stride=((1 << 16, 32 << 16), 1))
            store = tcgen05.St16x32bx2Op(tcgen05.Repetition.x32, tcgen05.Unpack.NONE)
        target = cute.make_tensor(tmem.ptr("Decoded"), layout)
        copy = tcgen05.make_tmem_copy(cute.make_copy_atom(store, Float32), target)
        part = copy.get_slice(me.tid)
        shape = part.partition_S(cute.make_identity_tensor(target.shape)).shape
        row = me.warp * 16 + me.lane % 16
        half = me.lane // 16
        for _ in cutlass.range(self.raw_stages(i) * width, unroll=1):
            # Release the packed stage as soon as both K64 chunks are in registers.
            # The previous MMA can still be reading our TMEM slot during decode.
            panels = []
            with raw.consume() as packed:
                # A scale word and its K64 codes always use the same panel index.
                for side in cutlass.range_constexpr(2):
                    if cutlass.const_expr(i == 5):
                        plane, panel = half, 2 * group + side
                    else:
                        plane, panel = group, 2 * side + half
                    src = cute.local_tile(
                        packed.data["Codes"][row, None, plane], (K // 8,), (panel,)
                    )
                    words = [
                        cute.recast_tensor(load_frag(src, offset, 8), Int32) for offset in (0, 8)
                    ]
                    scales = cute.recast_tensor(packed.data["Scales"][row, None, plane], Int32)
                    panels.append((words, scales[panel]))
            first = cute.recast_tensor(nvfp4_k64(*panels[0], shape), Float32)
            ready = decoded.acquire()
            base = target.iterator + ready.index * K
            cols = K // 4 if i == 5 else K // 2
            cute.copy(copy, first, part.partition_D(cute.make_tensor(base, layout)))
            second = cute.recast_tensor(nvfp4_k64(*panels[1], shape), Float32)
            cute.copy(copy, second, part.partition_D(cute.make_tensor(base + cols, layout)))
            ready.commit()
        return raw, decoded

    @cute.jit
    def multiply_packed(self, p: Params, decoded, inputs, acc, accs, i: cutlass.Constexpr, tmem):
        rows = 2 * M if i == 5 else M
        mma = token_mma(rows, self.tile[1], tcgen05.OperandSource.TMEM)
        shape = mma.partition_shape_A((rows, K))
        # make_fragment_A chooses a layout at TMEM column zero. Apply the
        # planned column offset afterwards (two BF16 weights per column).
        base = mma.make_fragment_A(
            cute.make_tensor(tmem.base, cute.make_layout(cute.append(shape, self.decoded.n * 2)))
        )
        weights = cute.make_tensor(base.iterator + 2 * tmem.cols("Decoded"), base.layout)
        if cutlass.const_expr(i == 5):
            layout = mma.make_fragment_C(
                cute.append(mma.partition_shape_C((rows, self.tile[1])), self.acc.n)
            ).layout
            accs = [cute.make_tensor(a.iterator, layout) for a in accs]
        # Target and draft batches stream packed Down's activations on B.
        direct = i == 7 and self.w4_down
        if cutlass.const_expr(direct):
            inputs = inputs.views(Down=p.down.fragment)
        else:
            inputs = inputs.views(B=p.b.fragment)
        tile = self.first_tile(i)
        for width in self.tile_counts(i):
            if self.owns(tile, i, width):
                with self.trace_region("tile"), acc.produce() as h:
                    if cutlass.const_expr(i == 5):
                        for k in cutlass.range(self.raw_stages(i), unroll=1):
                            with inputs.consume() as x, inputs.consume() as y:
                                for j in cutlass.range_constexpr(width):
                                    dst = accs[j][None, None, None, h.index]
                                    for half in cutlass.range_constexpr(2):
                                        with decoded.consume() as a:
                                            self.issue(
                                                mma,
                                                dst,
                                                weights,
                                                2 * a.index,
                                                (x, y)[half].view("B"),
                                                2 * k + half,
                                            )
                    elif cutlass.const_expr(direct):
                        dst = accs[0][None, None, None, h.index]
                        for k in cutlass.range(DOWN_STEPS, unroll=1):
                            with inputs.consume() as x:
                                down = x.view("Down", read=True, by="umma")
                                for pair in cutlass.range_constexpr(2):
                                    with decoded.consume() as a:
                                        for j in cutlass.range_constexpr(2):
                                            panel = 2 * pair + j
                                            self.issue(
                                                mma, dst, weights, 2 * a.index + j, down, k, panel
                                            )
                    else:
                        dst = accs[0][None, None, None, h.index]
                        # Each raw stage supplies two decoded K256 slots.
                        for k in cutlass.range(2 * self.raw_stages(i), unroll=1):
                            with decoded.consume() as a:
                                for j in cutlass.range_constexpr(2):
                                    with inputs.consume() as x:
                                        index = 2 * a.index + j
                                        self.issue(
                                            mma, dst, weights, index, x.view("B"), 2 * k + j
                                        )
        return decoded, inputs, acc

    @cute.jit
    def issue(self, mma, dst, weights, index, x, k, panel: cutlass.Constexpr = 0):
        for d in cutlass.range_constexpr(K // 16):
            issue = mma.with_()
            col = panel * (K // 16) + d
            issue.set(tcgen05.Field.ACCUMULATE, (k != 0) | (col != 0))
            cute.gemm(issue, dst, weights[None, None, d, index], x[None, None, col], dst)

    @role(warps=10, regs=64)
    @cute.jit
    def mma(
        self, p: Params, *, w: Consumer, decoded: Consumer, b: Consumer, acc: Producer, tmem: Tmem
    ):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in self.acc_names]
        for i in PROJECTIONS:
            if cutlass.const_expr(i == 7 and self.w4_down):
                decoded, w, acc = self.multiply_packed(p, decoded, w, acc, accs, i, tmem)
            elif cutlass.const_expr(i in self.indices):
                decoded, b, acc = self.multiply_packed(p, decoded, b, acc, accs, i, tmem)
            else:
                w, b, acc = self.multiply(p, w, b, acc, accs, i)
        return w, decoded, b, acc


class W4OnlyTarget(W4Target):
    """Without direct weights, warp 8 streams only Down activations."""

    # The loader/MMA group can donate 16 registers per thread to keep both
    # decode groups' panel addresses out of local memory.
    roles: ClassVar[dict[str, RoleConfig]] = {
        **W4Target.roles,
        "load_weights": RoleConfig(8, regs=48),
        "load_activations": RoleConfig(9, regs=48),
        "mma": RoleConfig(10, regs=48),
        "load_packed": RoleConfig(11, regs=48),
        "decode": RoleConfig(DECODE_GROUPS, regs=64, shared_body=True),
    }


class BatchW4Target(W4OnlyTarget):
    """Multicast every activation, including Down, to both CTAs of a pair.

    Six K128 stages fit even at 64 rows. A second loader and a separate Down
    ring would reduce that to three and cut the number of Down stages to two.
    """

    direct_stages = 0
    load_weights = None
    roles: ClassVar[dict[str, RoleConfig]] = {
        # The split attention loop needs 160. Keep 48 in the loader group:
        # NVBit injection faults after a donation down to 32.
        "compute": RoleConfig(range(8), regs=160),
        "load_activations": RoleConfig(9, regs=48),
        "load_packed": RoleConfig(11, regs=48),
        "decode": RoleConfig(DECODE_GROUPS, regs=56, shared_body=True),
    }

    @role(warps=10, regs=48)
    @cute.jit
    def mma(self, p: Params, *, decoded: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in self.acc_names]
        for i in PROJECTIONS:
            decoded, b, acc = self.multiply_packed(p, decoded, b, acc, accs, i, tmem)
        return decoded, b, acc
