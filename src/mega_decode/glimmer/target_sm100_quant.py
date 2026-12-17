"""Weight-only NVFP4 for Glimmer's SM100 target.

Warp 11 loads two 64x128 panels in the original checkpoint layout. Two
four-warp groups alternate stages. Each expands both panels from E2M1
and E4M3 to BF16 in tensor memory, then publishes to warp 10 for MMA with
BF16 activations in ascending K order. No decoded weight leaves the CTA.

Gate and up share B, so one stage interleaves their rows in an M128 MMA.
Other projections pair two consecutive K tiles of an M64 MMA instead.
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
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from mega_decode.glimmer.target_sm100 import (
    ACC_NAMES,
    DOWN_STEPS,
    FULL_CTAS,
    PROJECTIONS,
    K,
    M,
    Params,
    T,
    TargetKernel,
)
from mega_decode.megakernel.constants import EVICT_FIRST
from mega_decode.megakernel.quant_gemv import nvfp4_k64
from mega_decode.megakernel.regmath import load_frag
from mega_decode.megakernel.ring import tma_atom, tma_partition

CODES = (M, K // 4)  # Four packed weights per BF16 storage element.
SCALES = (M, 16)  # Minimum TMA row: scales for two consecutive K128 tiles.
STAGE_BYTES = 2 * M * (CODES[1] * 2 + SCALES[1])
DECODE_GROUPS = (range(12, 16), range(16, 20))


def code_layout(*modes):
    # Each lane reads a K64 half-row. SW64 spreads adjacent rows over the shared banks.
    shape = (*CODES, *modes)
    layout = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, layout)


class W4Target(TargetKernel):
    direct_stages = 6
    # Even with Down off B, four multicast stages slowed mixed T16 replay on GB200.
    activation_stages = 8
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
    ):
        super().__init__(eps, post_eps, scale, ctas, packing)
        codes = self.smem_plan.buffer("Codes", BFloat16, align=512)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        self.raw = Ring(
            6,
            Tma(STAGE_BYTES),
            Warps,
            consumer_sharing=Sharing.ROUND_ROBIN,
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
        self.indices = tuple(i for i, f in enumerate(packing) if f == 4)

    def stages_per_tile(self, i: int) -> int:
        # Every tile starts with group 0, including after skipped projections.
        stages, tail = divmod(self.steps[i], 1 if i == 5 else 2)
        assert tail == 0 and stages % 2 == 0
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
            mma.make_fragment_C(shape).layout, cute.make_layout(self.acc.n, stride=T)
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
        count = self.stages_per_tile(i)
        for k in cutlass.range(count, unroll=2 if i == 7 else 1):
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
                        cute.copy(
                            sa, sg[None, row, panel // 2], sd[None, half], tma_bar_ptr=h.barrier
                        )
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
        count = self.stages_per_tile(i) * width
        for j in cutlass.range(count // 2, unroll=1):
            # Release the packed stage as soon as both panels are in registers.
            # The previous MMA can still be reading our TMEM slot during decode.
            panels = []
            with raw.consume() as packed:
                # Gate/up: the half-warp selects the projection and the store
                # selects the K64 half. For K256 those roles swap.
                for side in cutlass.range_constexpr(2):
                    plane = half if cutlass.const_expr(i == 5) else side
                    panel = side if cutlass.const_expr(i == 5) else half
                    src = cute.local_tile(
                        packed.data["Codes"][row, None, plane], (K // 8,), (panel,)
                    )
                    words = [
                        cute.recast_tensor(load_frag(src, offset, 8), Int32) for offset in (0, 8)
                    ]
                    scales = cute.recast_tensor(packed.data["Scales"][row, None, plane], Int32)
                    # Each scale row spans two K128 steps. Gate/up visits all
                    # pairs at the same K before advancing to the next step.
                    k = ((2 * j + group) // width) % 2 if cutlass.const_expr(i == 5) else side
                    panels.append((words, scales[2 * k + panel]))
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
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BFloat16,
                Float32,
                (rows, T, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        shape = mma.partition_shape_A((rows, K))
        # make_fragment_A chooses a layout at TMEM column zero. Apply the
        # planned column offset afterwards (two BF16 weights per column).
        base = mma.make_fragment_A(
            cute.make_tensor(tmem.base, cute.make_layout(cute.append(shape, self.decoded.n * 2)))
        )
        weights = cute.make_tensor(base.iterator + 2 * tmem.cols("Decoded"), base.layout)
        if cutlass.const_expr(i == 5):
            layout = mma.make_fragment_C(
                cute.append(mma.partition_shape_C((rows, T)), self.acc.n)
            ).layout
            accs = [cute.make_tensor(a.iterator, layout) for a in accs]
        if cutlass.const_expr(i == 7):
            inputs = inputs.views(Down=p.down.fragment)
        else:
            inputs = inputs.views(B=p.b.fragment)
        tile = self.first_tile(i)
        for width in self.tile_counts(i):
            if self.owns(tile, i, width):
                with self.trace_region("tile"), acc.produce() as h:
                    if cutlass.const_expr(i == 5):
                        for k in cutlass.range(self.stages_per_tile(i), unroll=1):
                            with inputs.consume() as x:
                                for j in cutlass.range_constexpr(width):
                                    with decoded.consume() as a:
                                        dst = accs[j][None, None, None, h.index]
                                        self.issue(mma, dst, weights, 2 * a.index, x.view("B"), k)
                    elif cutlass.const_expr(i == 7):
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
                        for k in cutlass.range(self.stages_per_tile(i), unroll=1):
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
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in ACC_NAMES]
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
