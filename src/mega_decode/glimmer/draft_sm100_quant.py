"""DFlash-2's W4A16 noise layer on B200: one cooperative launch of 144 CTAs per layer.

The schedule is draft_sm100_tmem's: whole 64-row tiles, one per CTA, across every
slot's tokens. Here 26 CTAs take each BF16 convolution projection, 96 take Q/K/V,
104 take O and Down. Gate and up interleave in M128 MMAs, two or three pairs per
CTA (target_sm100.GateWaves).

Warp 8 streams the two convolution matrices. With one block it then reuses that
ring for Down's K512 activations; more tokens need the activation ring's K128
stages. Warp 11 streams the packed weights to the decode warps 12..19, exactly as
in the target (target_sm100_quant). Warp 10 multiplies in ascending K order.

Each projection accumulates BF16 products in FP32 tensor memory, K16 per MMA
in ascending K. The seven W4A16 results take weight_scale_2 in FP32 before
rounding to BF16; activations are never quantized. O and Down round to BF16
before the output convolution, which rounds again before the residual add.
"""

from typing import ClassVar

import cutlass
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    SmemPlan,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.tmem import TMEM_COLS
from cutlass import BFloat16, Float32, Int64, Uint8, cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from mega_decode.glimmer.dims import H
from mega_decode.glimmer.draft_sm100 import ACTIVATED, CONV_ROWS, CTAS, OUTPUT_READY, edges
from mega_decode.glimmer.draft_sm100_tmem import (
    CONV_ATTENTION,
    CONV_MLP,
    DOWN,
    GATE,
    KEY,
    ORDER,
    OUTPUT,
    QKV_CTAS,
    QUERY,
    SHAPES,
    UP,
    VALUE,
    TmemDraft,
)
from mega_decode.glimmer.target_sm100 import (
    DOWN_K,
    DOWN_STEPS,
    PAIR_NAMES,
    GateWaves,
    I,
    K,
    M,
    Params,
    T,
)
from mega_decode.glimmer.target_sm100_quant import (
    CODES,
    DECODE_GROUPS,
    SCALES,
    STAGE_BYTES,
    W4Target,
    code_layout,
)
from mega_decode.megakernel.constants import COMPUTE_WARPS, EVICT_FIRST
from mega_decode.megakernel.grid_sync import COUNTER_STRIDE, join_groups
from mega_decode.megakernel.regmath import swiglu
from mega_decode.megakernel.ring import tma_atom
from mega_decode.megakernel.tc_mma import token_mma

PACKED = (QUERY, KEY, VALUE, OUTPUT, GATE, UP, DOWN)  # The layer ABI's seven matrices.
DIRECT = (CONV_ATTENTION, CONV_MLP)
assert all(SHAPES[i][1] % (4 * K) == 0 for i in PACKED)
# The CTAs without a third gate/up pair publish Down's K prefix on a counter
# of their own, past draft_sm100's edges, as in the target.
PREFIX = OUTPUT_READY + 1
# With several blocks, the direct ring takes what four activation stages leave
# of 128 KiB beside the packed stages and DB.
ACTIVATION_STAGES = 4
RING_BYTES = 128 << 10


class W4DraftKernel(TmemDraft, WarpSpecialized):
    """Full-block W4A16 denoise with BF16 convolutions, using the layer.compile_layer ABI.

    Without a batch, one int64 position starts the block. With one, each of its
    slots takes an int32 position and its own cache.
    """

    mixed = True
    factors = (4,) * len(PACKED)
    # Three M128 gate/up pairs need an accumulator each; every other tile uses the first.
    acc_names = PAIR_NAMES
    roles: ClassVar[dict[str, RoleConfig]] = {
        # The loader/MMA group donates registers to the decode groups, as in W4OnlyTarget.
        "load_packed": RoleConfig(11, regs=48),
        "decode": RoleConfig(DECODE_GROUPS, regs=64, shared_body=True),
    }

    def __init__(self, eps: float, batch: int = 0):
        self.norm_eps = eps
        self.configure_batch(batch)
        n = self.fixed_tokens
        self.waves = GateWaves(CTAS)
        self.edges = (
            *edges(CONV_ROWS // M, QKV_CTAS, H // M, CTAS, batch),
            (self.waves.early, H // M),
        )
        assert len(self.edges) == PREFIX + 1 <= COUNTER_STRIDE
        self.tile = (M, n, K)
        self.steps = tuple(cols // K for _, cols in SHAPES)
        self.owners = tuple(
            CTAS if i in (GATE, UP) else rows // M for i, (rows, _) in enumerate(SHAPES)
        )
        self.indices = PACKED
        # One direct stage holds K512 of a single block's activations, as in the target.
        self.w4_down = n == T
        activation = n * K * 2
        direct_stages = stages = 6
        if not self.w4_down:
            stages = ACTIVATION_STAGES
            direct_stages = (RING_BYTES - stages * activation) // (M * K * 2)
        self.smem_plan = SmemPlan()
        a = self.smem_plan.buffer("A", BFloat16, align=1024)
        buffers = {"A": a}
        if self.w4_down:
            self.down_tile = (M, T, DOWN_K)
            # Keep one cursor: each empty barrier protects the last convolution
            # MMA's read before the first Down activation reuses that slot.
            buffers["Down"] = self.smem_plan.buffer("Down", BFloat16, align=1024, overlaps=a)
        self.w = Ring(direct_stages, Tma(M * K * 2), Umma, buffer=buffers, wait="suspend")
        b = self.smem_plan.buffer("B", BFloat16, align=1024)
        self.smem_plan.buffer("DB", Float32, align=16)
        self.b = Ring(stages, Tma(activation), Umma, buffer={"B": b}, wait="spin")
        codes = self.smem_plan.buffer("Codes", BFloat16, align=1024)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        self.raw = Ring(4, Tma(STAGE_BYTES), Warps, buffer={"Codes": codes, "Scales": scales})
        self.decoded = Ring(
            2,
            Warps,
            Umma,
            producer_sharing=Sharing.ROUND_ROBIN,
            commit_fence="tmem_store",
            wait="spin",
        )

        def tmem_plan(slots: int) -> TmemPlan:
            plan = TmemPlan()
            for name in self.acc_names:
                plan.region(name, n, slots)
            return plan.region("Decoded", K, self.decoded.n)

        # A second tile's accumulators fit beside the decoded weights up to two blocks.
        fits = tmem_plan(2).used_cols <= TMEM_COLS
        self.acc = Ring(2 if fits else 1, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = tmem_plan(self.acc.n)
        self.sync = NamedBarrier(threads=COMPUTE_WARPS * 32)
        # The compute warps hand each published activation to its loader warp.
        self.ready = NamedBarrier(threads=(COMPUTE_WARPS + 1) * 32)
        if self.w4_down:
            self.direct_ready = NamedBarrier(threads=(COMPUTE_WARPS + 1) * 32)

    @property
    def down_ready(self) -> NamedBarrier:
        return self.direct_ready if self.w4_down else self.ready

    def get_name(self) -> str:
        tokens = f"_n{self.fixed_tokens}" if self.independent else ""
        return f"glimmer_layer_draft_w4_tc64_{CTAS}{tokens}_k{K}_w{self.w.n}_b{self.b.n}"

    # The packed stream, its decode into tensor memory and its MMAs are the target's. They
    # read tile, steps, owners, waves, indices and w4_down by draft_sm100_tmem's numbering.
    raw_stages = W4Target.raw_stages
    tile_counts = W4Target.tile_counts
    owns = W4Target.owns
    extra_layouts = W4Target.extra_layouts
    load_packed = W4Target.load_packed
    load_tile = W4Target.load_tile
    decode = W4Target.decode
    expand = W4Target.expand
    multiply_packed = W4Target.multiply_packed
    issue = W4Target.issue

    @role(warps=8, regs=48)
    @cute.jit
    def load_weights(self, p: Params, *, w: Producer, me: Local):
        t = cute.arch.block_idx()[0]
        w = w.views(A=p.a.dest)
        for conv in cutlass.range_constexpr(len(DIRECT)):
            i = DIRECT[conv]
            if t < self.owners[i]:
                with self.trace_region("tile"):
                    for k in cutlass.range(self.steps[i], unroll=1):
                        with w.produce() as s:
                            cute.copy(
                                p.a.atoms[conv],
                                p.a.tiles[conv][None, t, k],
                                s.view("A", write=True, by="tma"),
                                tma_bar_ptr=s.barrier,
                                cache_policy=Int64(EVICT_FIRST),
                            )
        if cutlass.const_expr(self.w4_down):
            w = w.views(Down=p.down.dest)
            self.down_ready.sync()
            w = self.stream_down(p, w, me, p.down, 0, "Down", DOWN_STEPS)
        return w

    @role(warps=9, regs=48)
    @cute.jit
    def load_activations(self, p: Params, *, b: Producer, me: Local):
        b = self.stream_activations(p, b, me, False)
        if cutlass.const_expr(not self.w4_down):
            self.ready.sync()
            b = self.stream_down(p, b, me, p.b, 3, "B", self.steps[DOWN])
        return b

    @cute.jit
    def stream_down(
        self,
        p: Params,
        ring,
        me: Local,
        source: cutlass.Constexpr,
        operand: cutlass.Constexpr,
        view: cutlass.Constexpr,
        steps: cutlass.Constexpr,
    ):
        """Load SwiGLU's K prefix once the two-pair CTAs publish it, then the tail's."""
        prefix = self.waves.down_split(steps)
        for edge, first, last in ((PREFIX, 0, prefix), (ACTIVATED, prefix, steps)):
            writers, readers = self.edges[edge]
            join_groups(p.state.iterator + edge, me.lane, writers, readers)
            if cute.arch.block_idx()[0] < readers:
                with self.trace_region("tile"):
                    for k in cutlass.range(first, last, unroll=1):
                        with ring.produce() as s:
                            cute.copy(
                                source.atoms[operand],
                                source.tiles[operand][None, 0, k],
                                s.view(view, write=True, by="tma"),
                                tma_bar_ptr=s.barrier,
                            )
        return ring

    @cute.jit
    def multiply(self, p: Params, w, b, acc, accs, i: cutlass.Constexpr):
        """TargetKernel.multiply for one BF16 tile per owner."""
        w = w.views(A=p.a.fragment)
        b = b.views(B=p.b.fragment)
        if self.first_tile(i) < self.owners[i]:
            with self.trace_region("tile"), acc.produce() as h:
                dst = accs[0][None, None, None, h.index]
                for k in cutlass.range(self.steps[i], unroll=1):
                    with b.consume() as x, w.consume() as a:
                        for d in cutlass.range_constexpr(K // 16):
                            issue = p.mma.with_()
                            issue.set(tcgen05.Field.ACCUMULATE, (k != 0) | (d != 0))
                            cute.gemm(
                                issue,
                                dst,
                                a.view("A", None, None, d, read=True, by="umma"),
                                x.view("B", None, None, d),
                                dst,
                            )
        return w, b, acc

    @role(warps=10, regs=48)
    @cute.jit
    def mma(
        self, p: Params, *, w: Consumer, decoded: Consumer, b: Consumer, acc: Producer, tmem: Tmem
    ):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in self.acc_names]
        for i in ORDER:
            if cutlass.const_expr(i in DIRECT):
                w, b, acc = self.multiply(p, w, b, acc, accs, i)
            elif cutlass.const_expr(i == DOWN and self.w4_down):
                decoded, w, acc = self.multiply_packed(p, decoded, w, acc, accs, i, tmem)
            else:
                decoded, b, acc = self.multiply_packed(p, decoded, b, acc, accs, i, tmem)
        return w, decoded, b, acc

    @cute.jit
    def store(self, p: Params, me: Local, acc, accs, out, i: cutlass.Constexpr):
        """TargetKernel.store for BF16 outputs, one block of tokens at a time.

        Each lane stores one feature of eight tokens, so more blocks need no more registers.
        """
        block = token_mma(M, T, tcgen05.OperandSource.SMEM)
        tile = block.make_fragment_C(block.partition_shape_C((M, T)))
        layout = self.accumulator_layout(tile)
        t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x8), Float32), tile
        ).get_slice(me.tmem_row % 128)
        transposed = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 0]))
        thr = block.get_slice(0)
        first = self.first_tile(i)
        if first < self.owners[i]:
            with self.trace_region("tile"), acc.consume() as h:
                for block_index in cutlass.range_constexpr(self.fixed_tokens // T):
                    column = block_index * T
                    if cutlass.const_expr(i == GATE):
                        # The M128 MMA interleaves 16 gate and 16 up rows per warp. Each
                        # warpgroup reads one pair. Group 0 also takes a tail CTA's third.
                        for n in cutlass.range_constexpr(I // H):
                            sources = [
                                cute.make_tensor(
                                    accs[n].iterator + j * (16 << 16) + column, layout
                                )[None, None, None, h.index]
                                for j in range(2)
                            ]
                            c = cute.local_tile(
                                transposed, (M, T), (self.waves.tile(first, n), block_index)
                            )
                            if (me.warp // 4 == n % 2) & ((n < 2) | self.waves.third(first)):
                                self.store_tile(
                                    p, t2r, t2r.partition_D(thr.partition_C(c)), sources, i
                                )
                    elif me.warp < 4:
                        source = cute.make_tensor(accs[0].iterator + column, layout)
                        c = cute.local_tile(transposed, (M, T), (first, block_index))
                        self.store_tile(
                            p,
                            t2r,
                            t2r.partition_D(thr.partition_C(c)),
                            [source[None, None, None, h.index]],
                            i,
                        )
        return acc

    @cute.jit
    def store_tile(self, p: Params, t2r, dst, sources, i: cutlass.Constexpr):
        # Gate and up share a tile; every other projection reads one accumulator.
        projections = (GATE, UP) if i == GATE else (i,)
        values = []
        for j in cutlass.range_constexpr(len(projections)):
            value = cute.make_rmem_tensor(dst.shape, Float32)
            cute.copy(t2r, t2r.partition_S(sources[j]), value)
            if cutlass.const_expr(projections[j] in PACKED):
                # weight_scale_2 multiplies the FP32 K reduction, as in the target.
                scale = p.scales[PACKED.index(projections[j])][1][0]
                for e in cutlass.range_constexpr(cute.size(dst)):
                    value[e] = value[e] * scale
            values.append(value)
        for e in cutlass.range_constexpr(cute.size(dst)):
            if cutlass.const_expr(i == GATE):
                dst[e] = swiglu(values[0][e], values[1][e])
            else:
                dst[e] = BFloat16(values[0][e])

    @role(warps=range(COMPUTE_WARPS), regs=152)
    @cute.jit
    def compute(self, p: Params, *, acc: Consumer, tmem: Tmem, me: Local):
        return self.compute_tmem(p, acc, tmem, me)

    def packed_operands(self, matrices, scales):
        op = cpasync.CopyBulkTensorTileG2SOp()
        return tuple(
            (
                cpasync.make_tiled_tma_atom(op, matrix, code_layout(), CODES),
                tma_atom(scale[0], SCALES),
            )
            for matrix, scale in zip(matrices, scales, strict=True)
        )
