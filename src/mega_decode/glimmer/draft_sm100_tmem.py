"""DFlash-2 tensor-memory schedule for independent noise blocks on B200.

A CTA streams one 64-row projection tile across every slot's 16 tokens.
The target's direct BF16 MMAs cover K in steps of 128; three gate/up pairs
reuse each activation. Warp 8 loads weights, 9 waits on the grid and loads
activations, 10 issues MMAs. Warps 0..7 drain tensor memory and perform
normalization, convolution and attention. Only the weight path, MMA and
scale/store details differ for the packed assistant.
"""

import cutlass
import cutlass.utils.blackwell_helpers as sm100
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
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
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from mega_decode.glimmer import draft_conv, layer_norm
from mega_decode.glimmer.draft_sm100 import (
    ACTIVATED,
    ATTENDED,
    ATTENTION_DELTA,
    CONV_ROWS,
    DB_SHAPE,
    FFN,
    GATE_INPUT,
    INPUT,
    MLP_DELTA,
    NKV,
    NQ,
    OUTPUT_READY,
    PREPARED,
    PROJECTED,
    QKV_INPUT,
    RESIDUAL,
    DraftAttention,
    edges,
)
from mega_decode.glimmer.layer_sync import join_groups
from mega_decode.glimmer.target_sm100 import (
    ACC_NAMES,
    MLP_CTAS,
    H,
    I,
    K,
    M,
    Operands,
    Params,
    TargetKernel,
)
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS, EVICT_FIRST

# Retain the target helpers' Gate=5 and Down=7. The attention delta projection
# replaces the target's attention gate; the second delta follows Down.
QUERY, KEY, VALUE, CONV_ATTENTION, OUTPUT, GATE, UP, DOWN, CONV_MLP = range(9)
ORDER = (CONV_ATTENTION, QUERY, KEY, VALUE, OUTPUT, CONV_MLP, GATE, DOWN)
SHAPES = (
    *DraftAttention.shapes[:3],
    (CONV_ROWS, H),
    *DraftAttention.shapes[3:],
    (CONV_ROWS, H),
)
QUERY_CTAS, KV_CTAS = NQ * 128 // M, NKV * 128 // M
QKV_CTAS = QUERY_CTAS + 2 * KV_CTAS
FIRST_CTA = {KEY: QUERY_CTAS, VALUE: QUERY_CTAS + KV_CTAS}
assert SHAPES[GATE] == SHAPES[UP] == (I, H) and SHAPES[DOWN] == (H, I)
assert all(rows % M == 0 and cols % K == 0 for rows, cols in SHAPES)


def token_mma(rows: int, tokens: int, source) -> cute.TiledMma:
    return cute.make_tiled_mma(
        tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (rows, tokens, 16),
            tcgen05.CtaGroup.ONE,
            source,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
    )


class TmemDraft(DraftAttention):
    """Shared 8-warp row phases and the grid-to-activation-loader handoff."""

    scratch_align = 32
    acc_names = ACC_NAMES

    @property
    def norm_sync(self) -> NamedBarrier:
        return self.sync

    @cute.jit
    def first_tile(self, i: cutlass.Constexpr):
        tile = cute.arch.block_idx()[0]
        first = FIRST_CTA.get(i, 0)
        if cutlass.const_expr(first != 0):
            tile = cutlass.select_(tile >= first, tile - first, self.owners[i])
        return tile

    @cute.jit
    def publish(self, ready: cutlass.Constexpr):
        cute.arch.fence_proxy("async.global")
        ready.sync()

    @cute.jit
    def stream_activations(self, p: Params, b, me: Local, down: cutlass.Constexpr = True):
        b = b.views(B=p.b.dest)
        for edge, operand, i in (
            (INPUT, 0, CONV_ATTENTION),
            (QKV_INPUT, 1, QUERY),
            (ATTENDED, 2, OUTPUT),
            (FFN, 0, CONV_MLP),
            (GATE_INPUT, 1, GATE),
            (ACTIVATED, 3, DOWN),
        ):
            if cutlass.const_expr(i != DOWN or (down and not self.w4_down)):
                self.ready.sync()
                writers, readers = self.edges[edge]
                join_groups(p.state.iterator + edge, me.lane, writers, readers)
                if cute.arch.block_idx()[0] < readers:
                    with self.trace_region("tile"):
                        for k in cutlass.range(self.steps[i], unroll=1):
                            with b.produce() as s:
                                cute.copy(
                                    p.b.atoms[operand],
                                    p.b.tiles[operand][None, 0, k],
                                    s.view("B", write=True, by="tma"),
                                    tma_bar_ptr=s.barrier,
                                )
        return b

    @cute.jit
    def compute_tmem(self, p: Params, acc, tmem: Tmem, me: Local):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in self.acc_names]
        norm, proj, q, k, v, attn, act, delta, partial = p.scratch
        before, ffn, q_norm, k_norm, attention_base, mlp_base = p.norms
        db = self.buffer("DB")
        t = cute.arch.block_idx()[0]
        with self.trace_region("input.norm"):
            if t < self.fixed_tokens:
                layer_norm.normalize(p.x, norm, before, self.norm_eps, False, t, db, self.sync, me)
            self.publish(self.ready)
        with self.trace_region("conv.attention"):
            acc = self.store(p, me, acc, accs, delta, CONV_ATTENTION)
            self.exchange(p, me, ATTENTION_DELTA)
            if t < self.fixed_tokens:
                draft_conv.apply(norm, proj, attention_base, delta, t, me, False)
            self.publish(self.ready)
        with self.trace_region("qkv"):
            for i in (QUERY, KEY, VALUE):
                acc = self.store(p, me, acc, accs, p.scratch[2 + i], i)
            self.exchange(p, me, PROJECTED)
        with self.trace_region("qkv.prepare"):
            self.prepare_attention(p, me, q, k, v, q_norm, k_norm)
            self.exchange(p, me, PREPARED)
        with self.trace_region("attention"):
            self.attend(p, me, q, attn, partial)
            self.publish(self.ready)
        with self.trace_region("out.proj"):
            acc = self.store(p, me, acc, accs, proj, OUTPUT)
            self.exchange(p, me, RESIDUAL)
        with self.trace_region("residual.norm"):
            if t < self.fixed_tokens:
                draft_conv.apply(proj, p.x, attention_base, delta, t, me, True)
                layer_norm.normalize(p.x, norm, ffn, self.norm_eps, False, t, db, self.sync, me)
            self.publish(self.ready)
        with self.trace_region("conv.mlp"):
            acc = self.store(p, me, acc, accs, delta, CONV_MLP)
            self.exchange(p, me, MLP_DELTA)
            if t < self.fixed_tokens:
                draft_conv.apply(norm, proj, mlp_base, delta, t, me, False)
            self.publish(self.ready)
        with self.trace_region("mlp.gate_up"):
            acc = self.store(p, me, acc, accs, act, GATE)
            self.publish(self.down_ready)
        with self.trace_region("mlp.down"):
            acc = self.store(p, me, acc, accs, proj, DOWN)
            self.exchange(p, me, OUTPUT_READY)
        with self.trace_region("residual.out"):
            if t < self.fixed_tokens:
                draft_conv.apply(proj, p.x, mlp_base, delta, t, me, True)
        return acc

    def accumulator_layout(self, tile: cute.Tensor) -> cute.Layout:
        # Keep slots in separate columns even for M64: a TMEM-source MMA's
        # weight and accumulator must address the same datapaths.
        return cute.append(tile.layout, cute.make_layout(self.acc.n, stride=self.fixed_tokens))

    @cute.kernel
    def kernel(self, mma, layouts, atoms, sources, args, scales, packed):
        named = {
            "A": layouts[0],
            "B": layouts[1],
            "DB": cute.make_layout(cute.size(cute.make_layout(DB_SHAPE))),
            **self.extra_layouts(),
        }
        if cutlass.const_expr(self.w4_down):
            named["Down"] = layouts[2]
        self.begin_roles(layouts=named)
        thr = mma.get_slice(0)
        a, b = self.buffer("A"), self.buffer("B")
        a_parts = [
            tma_partition_tiles(
                atom,
                a,
                thr.partition_A(
                    cute.local_tile(src, self.tile, (None, None, None), proj=(1, None, 1))
                ),
            )
            for atom, src in zip(atoms[0], sources[0])
        ]
        b_parts = [
            tma_partition_tiles(
                atom,
                b,
                thr.partition_B(
                    cute.local_tile(src, self.tile, (None, None, None), proj=(None, 1, 1))
                ),
            )
            for atom, src in zip(atoms[1], sources[1])
        ]
        down = None
        if cutlass.const_expr(self.w4_down):
            buffer = self.buffer("Down")
            dest, src = tma_partition_tiles(
                atoms[2],
                buffer,
                thr.partition_B(
                    cute.local_tile(
                        sources[2], self.down_tile, (None, None, None), proj=(None, 1, 1)
                    )
                ),
            )
            down = Operands(
                (atoms[2],),
                (src,),
                StageView(dest, axis=1),
                StageView(mma.make_fragment_B(buffer), axis=3),
            )
        tile = mma.make_fragment_C(mma.partition_shape_C(self.tile[:2]))
        self.run_roles(
            Params(
                Operands(
                    atoms[0],
                    tuple(src for _, src in a_parts),
                    StageView(a_parts[0][0], axis=1),
                    StageView(mma.make_fragment_A(a), axis=3),
                ),
                Operands(
                    atoms[1],
                    tuple(src for _, src in b_parts),
                    StageView(b_parts[0][0], axis=1),
                    StageView(mma.make_fragment_B(b), axis=3),
                ),
                down,
                mma,
                tile,
                self.accumulator_layout(tile),
                *args,
                Int32(0),
                scales,
                packed,
            )
        )

    @cute.jit
    def __call__(
        self,
        weights: tuple,
        norms: tuple,
        x: cute.Tensor,
        scratch: tuple,
        keys: cute.Tensor,
        values: cute.Tensor,
        pos: cute.Tensor,
        freq: cute.Tensor,
        state: cute.Tensor,
        window: Int32,
        rope: Int32,
        taps: cute.Tensor,
        tap: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        bound, convs = weights
        if cutlass.const_expr(self.mixed):
            matrices, scales = bound
            direct = convs
        else:
            matrices, scales = (), ()
            direct = bound[:3] + convs[:1] + bound[3:] + convs[1:]
        mma = token_mma(M, self.fixed_tokens, tcgen05.OperandSource.SMEM)
        a = sm100.make_smem_layout_a(mma, self.tile, BFloat16, self.w.n)
        b = sm100.make_smem_layout_b(mma, self.tile, BFloat16, self.b.n)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        a_parts = [
            cute.nvgpu.make_tiled_tma_atom_A(op, w, cute.select(a, mode=[0, 1, 2]), self.tile, mma)
            for w in direct
        ]
        # Normalized and convolved inputs, attention output, then SwiGLU
        # unless the direct ring supplies Down's activations.
        b_parts = [
            cute.nvgpu.make_tiled_tma_atom_B(
                op, scratch[i], cute.select(b, mode=[0, 1, 2]), self.tile, mma
            )
            for i in ((0, 1, 5) if self.w4_down else (0, 1, 5, 6))
        ]
        layouts = [a, b]
        atoms = [tuple(atom for atom, _ in a_parts), tuple(atom for atom, _ in b_parts)]
        sources = [tuple(src for _, src in a_parts), tuple(src for _, src in b_parts)]
        if cutlass.const_expr(self.w4_down):
            stages = sm100.make_smem_layout_b(mma, self.down_tile, BFloat16, self.w.n)
            atom, src = cute.nvgpu.make_tiled_tma_atom_B(
                op, scratch[6], cute.select(stages, mode=[0, 1, 2]), self.down_tile, mma
            )
            layouts.append(stages)
            atoms.append(atom)
            sources.append(src)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma,
            tuple(layouts),
            tuple(atoms),
            tuple(sources),
            (norms, x, scratch, keys, values, pos, freq, state, window, rope, taps, tap),
            scales,
            self.packed_operands(matrices, scales),
        ).launch(**self.launch_config(grid=(self.ctas, 1, 1)), cooperative=True, stream=stream)


class BatchDraftKernel(TmemDraft, WarpSpecialized):
    """Row-major BF16 projections, three Gate/Up pairs on each of 104 CTAs."""

    mixed = w4_down = False
    factors = (1,) * len(SHAPES)
    waves = None
    multiply = TargetKernel.multiply
    store = TargetKernel.store
    store_tile = TargetKernel.store_tile
    extra_layouts = TargetKernel.extra_layouts
    packed_operands = TargetKernel.packed_operands

    def __init__(self, eps: float, batch: int):
        self.configure_batch(batch)
        self.norm_eps = eps
        self.tile = (M, self.fixed_tokens, K)
        self.steps = tuple(cols // K for _, cols in SHAPES)
        self.owners = tuple(
            MLP_CTAS if i in (GATE, UP) else rows // M for i, (rows, _) in enumerate(SHAPES)
        )
        self.edges = edges(CONV_ROWS // M, QKV_CTAS, MLP_CTAS, MLP_CTAS, batch)
        self.smem_plan = SmemPlan()
        a = self.smem_plan.buffer("A", BFloat16, align=1024)
        b = self.smem_plan.buffer("B", BFloat16, align=1024)
        self.smem_plan.buffer("DB", Float32, align=16)
        self.w = Ring(8, Tma(M * K * 2), Umma, buffer={"A": a})
        self.b = Ring(4, Tma(self.fixed_tokens * K * 2), Umma, buffer={"B": b})
        self.acc = Ring(1, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = TmemPlan()
        for name in ACC_NAMES:
            self.tmem_plan.region(name, self.fixed_tokens, self.acc.n)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.ready = NamedBarrier(threads=COMPUTE_THREADS + 32)

    @property
    def down_ready(self) -> NamedBarrier:
        return self.ready

    def get_name(self) -> str:
        return f"glimmer_layer_draft_batch_tc64_n{self.fixed_tokens}_w{self.w.n}_b{self.b.n}"

    @role(warps=8)
    @cute.jit
    def load_weights(self, p: Params, *, w: Producer):
        w = w.views(A=p.a.dest)
        for i in ORDER:
            tile = self.first_tile(i)
            if tile < self.owners[i]:
                with self.trace_region("tile"):
                    for k in cutlass.range(self.steps[i], unroll=1):
                        for j in cutlass.range_constexpr(len(ACC_NAMES) if i == GATE else 1):
                            with w.produce() as s:
                                cute.copy(
                                    p.a.atoms[i + j % 2],
                                    p.a.tiles[i + j % 2][None, tile + j // 2 * MLP_CTAS, k],
                                    s.view("A", write=True, by="tma"),
                                    tma_bar_ptr=s.barrier,
                                    cache_policy=Int64(EVICT_FIRST),
                                )
        return w

    @role(warps=9)
    @cute.jit
    def load_activations(self, p: Params, *, b: Producer, me: Local):
        return self.stream_activations(p, b, me)

    @role(warps=10)
    @cute.jit
    def mma(self, p: Params, *, w: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in ACC_NAMES]
        for i in ORDER:
            w, b, acc = self.multiply(p, w, b, acc, accs, i)
        return w, b, acc

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: Params, *, acc: Consumer, tmem: Tmem, me: Local):
        return self.compute_tmem(p, acc, tmem, me)
