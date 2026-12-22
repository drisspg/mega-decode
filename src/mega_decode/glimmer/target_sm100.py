"""B200 verification of one to four 16-token Glimmer blocks, one cooperative launch per layer.

Warp 8 streams direct weights across phase boundaries, then reuses that
ring for solo W4 Down activations. Warp 9 multicasts all other activations.
Both wait for the grid to publish their inputs. Warp 10 multiplies in
ascending K order, accumulating BF16 or FP8 products in FP32 tensor memory. The first
four compute warps read those tiles, joined by the other four for W4 gate/up.
All eight run the non-matrix phases.
While warp 0 hands results to the activation loader, warps 1..7 can prefetch weights.
Warp 11 warms the instruction stream on selected CTAs, or streams NVFP4
weights to the decode warps when the checkpoint needs W4A16 (target_sm100_quant).
W4 targets warm the second binary of a stack from warp 9 (load_activations).
"""

from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100
from attn_gym.warpdrive import (
    Cluster,
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    RoleConfig,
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
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint32, cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from mega_decode.glimmer import layer_attention, layer_norm, layer_quant
from mega_decode.glimmer.dims import H
from mega_decode.glimmer.packing import packed_shape
from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.attention import window_first
from mega_decode.megakernel.code_prefetch import prefetch_code
from mega_decode.megakernel.constants import (
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    EVICT_FIRST,
    HEAD_DIM,
    SMEM_BYTES,
    SMEM_HEADROOM,
    STRICT_CHECKS,
)
from mega_decode.megakernel.device import B200_SMS
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.grid_sync import (
    COHORT_SIZE,
    COUNTER_STRIDE,
    arrive_group,
    wait_for_group,
    writer_groups,
)
from mega_decode.megakernel.kv_quant import prefetch_nvfp4_row
from mega_decode.megakernel.regmath import swiglu
from mega_decode.megakernel.tc_mma import token_mma

M, T, K = 64, 16, 128
I, Q, KV = 19968, 4096, 256
# One direct-weight slot holds a T x K512 BF16 activation, enough for two
# consecutive K256 decoded slots. Both views use the same SW128 swizzle.
DOWN_K = M * K // T
assert DOWN_K == 4 * K and I % DOWN_K == 0
DOWN_STEPS = I // DOWN_K
SHAPES = ((Q, H), (KV, H), (KV, H), (Q, H), (H, Q), (I, H), (I, H), (H, I))
WIDTHS = (H, H, Q, KV, KV, Q, Q, I)
# Projections follow layer.Layers: Q, K, V, attention gate, O, gate, up, down.
# Gate and up share the same B fragment and take turns in the weight ring.
PROJECTIONS = (0, 1, 2, 3, 4, 5, 7)
QKVG_CTAS = (Q + KV) * 2 // M  # One 64-row Q/K/V/gate tile per CTA.
FULL_CTAS = B200_SMS  # One CTA per SM on a B200, the widest fixed Glimmer grid.
# The direct (BF16/FP8) schedule assigns three gate/up pairs per owner.
MLP_CTAS = H // M
# O and Down use 0..103. Move the last 44 gate/up triplets onto 104..147
# so those CTAs can stage gate/up early and 60..103 can stage Down early.
SHIFT = FULL_CTAS - MLP_CTAS
SHARED_CTAS = MLP_CTAS - SHIFT
OWNERS = tuple(min(rows, H) // M for rows, _ in SHAPES)
ACC_NAMES = ("gate0", "up0", "gate1", "up1", "gate2", "up2")
PAIR_NAMES = tuple(f"pair{j}" for j in range(I // H))
META_RECIPE = (4,) * 5 + (5,) * 3  # W4A16 attention, W4A4 MLP.
# Split-KV attention units: 2 KV heads x 4 parts of the block. Units interleave over
# the first UNITS * splits CTAs; their FP32 partials sit in a final scratch.
PARTS = T // layer_attention.UNIT_TOKENS
UNITS = KV // HEAD_DIM * PARTS
SPLITS = min(layer_attention.MAX_SPLITS, QKVG_CTAS // UNITS)
PARTIAL_WIDTH = UNITS * SPLITS * layer_attention.PARTIAL_FLOATS * 2 // T
FULL_WIDTHS = (*WIDTHS, PARTIAL_WIDTH)
assert layer_attention.KV_STAGE_FLOATS <= layer_attention.SPLIT_FLOATS  # Both share DB.

# Q, KV and attention gate occupy groups 0..7, 8 and 9..16. Use the padding
# between grid counters: each projection counter and KV_READY advances by
# eight exactly once per stream-ordered launch, including on uint32 wrap.
PROJECTED = COUNTER_STRIDE // 2
KV_READY = COUNTER_STRIDE // 4
KV_GROUP = Q // M // COHORT_SIZE
GATE_GROUP = KV_GROUP + 1

# Each attention CTA handles eight heads. The four following CTAs append KV;
# the next 64 can each take a second split on either resident grid.
ATTENTION_TASKS = T * Q // (8 * HEAD_DIM)
FIRST_HELPER = ATTENTION_TASKS + T * KV // (HEAD_DIM * COMPUTE_WARPS)
PAIR_FLAGS = writer_groups(FULL_CTAS) * COUNTER_STRIDE
# GB200 T16: the second CTA pays for its handoff at about eight 128-key stripes.
PAIR_MIN_KEYS = 8 * 16 * COMPUTE_WARPS
assert FIRST_HELPER + ATTENTION_TASKS <= QKVG_CTAS
assert 4 * COMPUTE_THREADS * 2 * ATTENTION_TASKS <= T * I // 2  # FP32 in BF16 act.
# Cohorts preparing the Q of one part of the block.
Q_GROUPS = ATTENTION_TASKS // PARTS // COHORT_SIZE
assert Q_GROUPS * PARTS * COHORT_SIZE == ATTENTION_TASKS
# Above this many visible keys the block splits them over UNITS * SPLITS CTAs.
SPLIT_MIN_KEYS = 4096

# Each edge uses a separate word in each cohort's cache line. All CTAs
# arrive once per edge, but only consumers wait, and only for the producers.
# SPLIT_DONE advances only for split-KV work. Q_READY advances on every batch
# layer, but only in split-KV layers for a solo history.
INPUT, ATTENTION, OUTPUT, FFN_INPUT, ACTIVATION, DOWN, Q_READY, SPLIT_DONE, BATCH_QKV = range(9)


def handoffs(rows: int, ctas: int) -> tuple[tuple[int, int], ...]:
    tasks = min(rows * (ATTENTION_TASKS // T), ctas)
    return (
        (rows, QKVG_CTAS),  # input norm -> Q/K/V/gate
        (tasks, MLP_CTAS),  # four attention tasks per token -> O
        (MLP_CTAS, rows),  # O -> residual
        (rows, MLP_CTAS),  # pre-FFN norm -> gate/up
        (MLP_CTAS, MLP_CTAS),  # SwiGLU -> down
        (MLP_CTAS, rows),  # down -> residual
        (ctas, ctas),  # prepared Q and appended KV -> attention
        (UNITS * SPLITS, tasks),  # partials -> merge
        (QKVG_CTAS, ctas),  # Q/K/V/gate -> preparation
    )


assert QKVG_CTAS % COHORT_SIZE == MLP_CTAS % COHORT_SIZE == 0
assert FULL_CTAS % COHORT_SIZE == COHORT_SIZE // 2
assert all(count % 2 == 0 for count in OWNERS)  # Multicast pairs need two active CTAs.
assert BATCH_QKV < PROJECTED < COUNTER_STRIDE  # BATCH_QKV and solo KV_READY share a word.


def pairs(start, window):
    """Use one decision for the whole block, based on its committed prefix."""
    return cutlass.min(start, window) >= PAIR_MIN_KEYS


def split_wide(start, window):
    """Split the block's keys over many CTAs; one decision for the whole block."""
    return cutlass.min(start, window) >= SPLIT_MIN_KEYS


@dataclass(frozen=True)
class GateWaves:
    """Spread the 312 W4 gate/up pairs across the grid, in Down's K order.

    Every CTA owns two adjacent tiles. Give the remaining third tiles to a
    tail of whole multicast pairs, starting on a cohort boundary. Down can
    consume the prefix as soon as the two-tile cohorts have published it.
    """

    ctas: int

    @property
    def extra(self) -> int:
        return I // M - 2 * self.ctas

    @property
    def early(self) -> int:
        return (self.ctas - self.extra) // COHORT_SIZE * COHORT_SIZE

    def third(self, t):
        return (t >= self.early) & (t < self.early + self.extra)

    def down_split(self, steps: int) -> int:
        # Every early CTA produces two M-row tiles. The loader's K width
        # must divide the published prefix, not just the complete activation.
        return 2 * self.early * M // (I // steps)

    def tile(self, t, pair: int):
        return 2 * t + pair if pair < 2 else 2 * self.ctas + t - self.early


@dataclass(frozen=True)
class Operands:
    atoms: tuple
    tiles: tuple
    dest: StageView
    fragment: StageView


@dataclass(frozen=True)
class Params:
    a: Operands | None
    b: Operands
    down: Operands | None
    mma: cute.TiledMma
    acc_tile: cute.Tensor
    acc_layout: cute.Layout
    norms: tuple
    x: cute.Tensor
    scratch: tuple
    keys: cute.Tensor | tuple  # BF16, or NVFP4 (codes, scales)
    values: cute.Tensor | tuple
    pos: cute.Tensor | tuple
    freq: cute.Tensor
    state: cute.Tensor
    window: Int32
    rope: Int32
    taps: cute.Tensor
    tap: Int32
    has_next: Int32
    scales: tuple
    packed: tuple


def fp8_operand(buffer):
    # recast_tensor drops the pointer swizzle. UMMA and TMA must use the same 128-byte boxes.
    ptr = cute.recast_ptr(buffer.iterator, cute.make_swizzle(3, 4, 3), Float8E4M3FN)
    return cute.make_tensor(ptr, cute.recast_layout(8, 16, buffer.layout))


class TargetKernel(WarpSpecialized):
    h, m, nq, nkv = H, I, 32, 2
    draft, split_kv = False, True
    fixed_tokens = T
    split_min_keys = SPLIT_MIN_KEYS
    lookahead = 4
    scratch_align = 16
    shapes = tuple(packed_shape(*shape) for shape in SHAPES)
    widths = WIDTHS
    # Poll independent pairs on separate cache lines, as for the cohort counters.
    state_words = PAIR_FLAGS + ATTENTION_TASKS * COUNTER_STRIDE

    direct_stages = 10
    # This wait also covers warp 8 stalling on O during attention.
    direct_wait = "suspend"
    activation_stages = 4
    activation_wait = "suspend"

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
        self.tree = tree
        if not 0 <= batch <= 4:
            raise ValueError("Glimmer targets take batch=0 for solo or 1..4 independent slots")
        if batch and packing != (() if self.direct_stages else META_RECIPE):
            raise ValueError("Batched Glimmer targets require packed BF16 or Meta NVFP4 weights")
        if batch and not packing and kv != BF16:
            raise ValueError(
                "Packed BF16 batches require BF16 KV; NVFP4 KV needs Meta NVFP4 weights"
            )
        self.batch = batch
        self.independent = batch != 0
        n = self.fixed_tokens = T * max(1, batch)
        self.handoffs = handoffs(n, ctas)
        # Only full-attention layers carry the split-KV path: even untaken, its code
        # slows the rest of the layer.
        self.full = full
        self.kv = kv
        if full:
            self.widths = FULL_WIDTHS
        self.mixed = bool(packing)
        self.factors = packing or (1,) * len(SHAPES)
        self.direct = tuple(
            i for i, factor in enumerate(self.factors) if not layer_quant.is_w4(factor)
        )
        if packing:
            self.shapes = SHAPES
            # The direct ring can describe BF16 and FP8, not separate W4 codes and scales.
            if any(layer_quant.is_w4(f) for f in packing[: self.lookahead]):
                self.lookahead = 0
        # Lookahead uses a common K extent for all four projections.
        assert len(set(self.factors[: self.lookahead])) <= 1
        # Direct stages hold twice as many E4M3 columns in the same bytes.
        self.steps = tuple(
            cols // (2 * K if factor == 2 else K)
            for (_, cols), factor in zip(SHAPES, self.factors, strict=True)
        )
        assert ctas in (FULL_CTAS, QKVG_CTAS)
        self.ctas = ctas
        self.waves = GateWaves(ctas) if layer_quant.is_w4(self.factors[5]) else None
        self.owners = tuple(
            ctas if self.waves and i in (5, 6) else n for i, n in enumerate(OWNERS)
        )
        # Pairs consume identical activations in the same order. Each CTA
        # issues half for B; only solo W4 Down has its own activation ring.
        self.cluster = Cluster(2, 1)
        self.tile = (M, n, K)
        self.eps, self.post_eps, self.scale = eps, post_eps, scale
        self.smem_plan = SmemPlan()
        self.w4_down = layer_quant.is_w4(self.factors[7]) and not batch
        self.down_tile = (M, T, DOWN_K)
        if batch and self.direct:
            # The split loop outlives the local accumulator cursor. Donate spare
            # loader registers or ptxas spills it on the compact SM100 grid.
            self.roles = {
                "compute": RoleConfig(range(8), regs=184),
                "load_weights": RoleConfig(8, regs=128),
                "load_activations": RoleConfig(9, regs=128),
                "mma": RoleConfig(10, regs=128),
                "warm": RoleConfig(11, regs=128, raw=True),
            }
            # Budget both rings beside the attention DB. Barriers and TMEM
            # bookkeeping precede the first 1024-byte-aligned ring.
            fixed = (
                SMEM_HEADROOM
                + layer_attention.SPLIT_FLOATS * 4
                + self.activation_stages * n * K * 2
            )
            stage_bytes = M * K * 2
            self.direct_stages = min(self.direct_stages, (SMEM_BYTES - fixed) // stage_bytes)
            self.packed_smem = fixed + self.direct_stages * stage_bytes
        if self.direct_stages:
            a = self.smem_plan.buffer("A", BFloat16, align=1024)
            buffers = {"A": a}
            if self.w4_down:
                # Keep one cursor: each empty barrier protects the last direct
                # MMA's read before the first Down activation reuses that slot.
                buffers["Down"] = self.smem_plan.buffer("Down", BFloat16, align=1024, overlaps=a)
            self.w = Ring(
                self.direct_stages, Tma(M * K * 2), Umma, buffer=buffers, wait=self.direct_wait
            )
        b = self.smem_plan.buffer("B", BFloat16, align=1024)
        self.smem_plan.buffer("DB", Float32, align=16)
        self.b = Ring(
            self.activation_stages,
            Tma(n * K * 2, multicast="m"),
            Umma,
            buffer={"B": b},
            wait=self.activation_wait,
        )
        # Each M128 W4 gate/up pair shares one accumulator. Decoded weights
        # occupy 256 more TMEM columns. Beyond two slots only one stage fits;
        # the second cursor also spills on the narrower W4 split kernels.
        paired_acc = self.independent and self.waves is not None
        self.acc_names = PAIR_NAMES if paired_acc else ACC_NAMES
        depth = 1 if paired_acc or batch > 2 else 2
        self.acc = Ring(depth, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = TmemPlan()
        for name in self.acc_names:
            self.tmem_plan.region(name, n, self.acc.n)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.ready = NamedBarrier(threads=64)  # compute warp 0 and warp 9
        if self.w4_down:
            # Warp 8 can reach Down before warp 9 has consumed earlier signals.
            self.down_ready = NamedBarrier(threads=64)

    def compact(self):
        return type(self).get_or_build(
            self.eps,
            self.post_eps,
            self.scale,
            QKVG_CTAS,
            packing=self.factors if self.mixed else (),
            full=self.full,
            kv=self.kv,
            batch=self.batch,
            tree=self.tree,
            **STRICT_CHECKS,
        )

    def get_name(self) -> str:
        storage = "mixed_" + "".join(map(str, self.factors)) if self.mixed else "packed"
        if self.independent:
            storage += f"_batch_n{self.fixed_tokens}"
        if self.tree:
            storage += "_tree"
        full = "_full" if self.full else ""
        if self.kv != BF16:
            full += f"_kv{self.kv}"
        return f"glimmer_layer_target_tc64_{storage}_pair_{self.ctas}_k{K}_w{self.direct_stages}_b{self.b.n}{full}"

    @cute.jit
    def first_tile(self, i: cutlass.Constexpr):
        tile = cute.arch.block_idx()[0]
        if cutlass.const_expr(i < 4):
            offset = sum(rows for rows, _ in SHAPES[i:4]) // M
            tile = cutlass.select_(tile < QKVG_CTAS, (tile + offset) % QKVG_CTAS, QKVG_CTAS)
        if cutlass.const_expr(i == 5 and self.ctas == FULL_CTAS and self.waves is None):
            tile = cutlass.select_(
                tile < SHARED_CTAS, tile, cutlass.select_(tile >= MLP_CTAS, tile - SHIFT, MLP_CTAS)
            )
        return tile

    @role(warps=11, raw=True)
    @cute.jit
    def warm(self, *, me: Local):
        if cutlass.const_expr(not self.checked):
            rank = cute.arch.grid_dim()[0] - 1 - cute.arch.block_idx()[0]
            prefetch_code(rank, warps=1, stride=8, replicas=2, first_warp=False)

    @role(warps=8)
    @cute.jit
    def load_weights(self, p: Params, *, w: Producer):
        if cutlass.const_expr(bool(self.direct)):
            w = w.views(A=p.a.dest)
        for i in PROJECTIONS:
            if cutlass.const_expr(i in self.direct):
                weight = self.direct.index(i)
                tile = self.first_tile(i)
                if tile < self.owners[i]:
                    with self.trace_region("tile"):
                        for k in cutlass.range(self.steps[i], unroll=1):
                            for j in cutlass.range_constexpr(len(ACC_NAMES) if i == 5 else 1):
                                with w.produce() as s:
                                    cute.copy(
                                        p.a.atoms[weight + j % 2],
                                        p.a.tiles[weight + j % 2][
                                            None, tile + j // 2 * MLP_CTAS, k
                                        ],
                                        s.view("A", write=True, by="tma"),
                                        tma_bar_ptr=s.barrier,
                                        cache_policy=Int64(EVICT_FIRST),
                                    )
        if cutlass.const_expr(self.w4_down):
            w = self.load_input(p, w, 7)
        return w

    @role(warps=9)
    @cute.jit
    def load_activations(self, p: Params, *, b: Producer):
        # Full layers with a separate split or NVFP4-KV binary start cold after the
        # sliding layers. Warp 11 loads W4 weights, so stream the text from this warp
        # while it waits for the input norm.
        if cutlass.const_expr(
            self.warm is None and (self.full or self.kv == NVFP4) and not self.checked
        ):
            rank = cute.arch.grid_dim()[0] - 1 - cute.arch.block_idx()[0]
            prefetch_code(rank, warps=1, stride=8, replicas=2, first_warp=False)
        for i in PROJECTIONS:
            if cutlass.const_expr(i != 7 or not self.w4_down):
                b = self.load_input(p, b, i)
        return b

    @cute.jit
    def input_ready(self, down: cutlass.Constexpr):
        if cutlass.const_expr(down and self.w4_down):
            self.down_ready.sync()
        else:
            self.ready.sync()

    @cute.jit
    def load_input(self, p: Params, ring, i: cutlass.Constexpr):
        if cutlass.const_expr(i == 7 and self.w4_down):
            inputs, operand, steps = p.down, 0, DOWN_STEPS
            ring = ring.views(Down=inputs.dest)
            name, mask = "Down", None
        else:
            inputs, operand, steps = p.b, 2 if i == 7 else int(i == 4), self.steps[i]
            ring = ring.views(B=inputs.dest)
            name, mask = "B", self.cluster.multicast("m").mask
        if cutlass.const_expr(i in (0, 4, 5, 7)):
            self.input_ready(i == 7)
        if self.first_tile(i) < self.owners[i]:
            with self.trace_region("tile"):
                for k in cutlass.range(steps, unroll=1):
                    if cutlass.const_expr(i == 7 and self.waves is not None):
                        tail = self.waves.down_split(steps)
                        if k == tail:
                            self.input_ready(True)
                    with ring.produce() as s:
                        cute.copy(
                            inputs.atoms[operand],
                            inputs.tiles[operand][None, 0, k],
                            s.view(name, write=True, by="tma"),
                            tma_bar_ptr=s.barrier,
                            mcast_mask=mask,
                        )
        return ring

    @cute.jit
    def multiply(self, p: Params, w, b, acc, accs, i: cutlass.Constexpr):
        # An FP8 instruction consumes 32 columns in the same bytes as BF16 K16.
        if cutlass.const_expr(self.factors[i] == 2):
            mma = cute.make_tiled_mma(
                tcgen05.MmaF8F6F4Op(
                    Float8E4M3FN,
                    Float8E4M3FN,
                    Float32,
                    (M, T, 32),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )
            a8 = fp8_operand(self.buffer("A"))
            b8 = fp8_operand(self.buffer("B"))
            af = StageView(mma.make_fragment_A(a8), axis=3)
            bf = StageView(mma.make_fragment_B(b8), axis=3)
        else:
            mma = p.mma
            af = p.a.fragment
            bf = p.b.fragment
        w = w.views(A=af)
        b = b.views(B=bf)
        tile = self.first_tile(i)
        if tile < self.owners[i]:
            with self.trace_region("tile"), acc.produce() as h:
                for k in cutlass.range(self.steps[i], unroll=1):
                    with b.consume() as x:
                        for j in cutlass.range_constexpr(len(ACC_NAMES) if i == 5 else 1):
                            dst = accs[j][None, None, None, h.index]
                            with w.consume() as a:
                                for d in cutlass.range_constexpr(K // 16):
                                    issue = mma.with_()
                                    issue.set(tcgen05.Field.ACCUMULATE, (k != 0) | (d != 0))
                                    cute.gemm(
                                        issue,
                                        dst,
                                        a.view("A", None, None, d, read=True, by="umma"),
                                        x.view("B", None, None, d),
                                        dst,
                                    )
        return w, b, acc

    @role(warps=10)
    @cute.jit
    def mma(self, p: Params, *, w: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in ACC_NAMES]
        for i in PROJECTIONS:
            w, b, acc = self.multiply(p, w, b, acc, accs, i)
        return w, b, acc

    @cute.jit
    def prefetch_gate_up(
        self,
        p: Params,
        warp,
        m,
        count: cutlass.Constexpr,
        start: cutlass.Constexpr,
        bias: cutlass.Constexpr,
    ):
        # 52 CTAs x 6 warps: one warp per pair of 64-row tiles. Each
        # pass touches different K slices outside the initial weight ring.
        if (m >= 0) & (m < MLP_CTAS // 2) & (warp < 6):
            tile = m + (MLP_CTAS // 2) * warp
            gate = (tile + warp * 3 + bias) % 8
            up = (gate + 1) % 8
            with self.trace_region("prefetch.gu"):
                for j in cutlass.range(count, unroll=1):
                    k = start + j * 8
                    with cute.arch.elect_one():
                        cute.prefetch(p.a.atoms[5], p.a.tiles[5][None, tile, k + gate])
                        cute.prefetch(p.a.atoms[6], p.a.tiles[6][None, tile, k + up])

    @cute.jit
    def prefetch_next(self, p: Params, warp, tile):
        # Use 68 CTAs that just finished Down, excluding the 16 residual
        # owners. CTAs without Down would issue these hints during
        # attention, long before the next layer can use them.
        if (p.has_next != 0) & (tile >= 0) & (tile < (Q + KV) // M):
            # Two passes by warps 1..7 across 52 BF16 or 26 FP8 K tiles.
            count = 2 * (COMPUTE_WARPS - 1)
            steps = self.steps[0]
            phase = (tile * 31) % steps
            atoms = p.a.atoms[len(self.direct) :]
            tiles = p.a.tiles[len(self.direct) :]
            with self.trace_region("prefetch.next"):
                for j in cutlass.range(warp, count, COMPUTE_WARPS - 1, unroll=1):
                    k = (j * steps + phase) // count
                    if tile < Q // M:
                        with cute.arch.elect_one():
                            cute.prefetch(atoms[0], tiles[0][None, tile, k])
                            cute.prefetch(atoms[3], tiles[3][None, tile, k])
                    else:
                        kv = tile - Q // M
                        with cute.arch.elect_one():
                            cute.prefetch(atoms[1], tiles[1][None, kv, k])
                            cute.prefetch(atoms[2], tiles[2][None, kv, k])

    @cute.jit
    def handoff(self, p: Params, me: Local, stage: cutlass.Constexpr):
        writers, readers = self.handoffs[stage]
        split = stage == ACTIVATION and self.waves is not None
        publish = stage in (INPUT, ATTENTION, FFN_INPUT, ACTIVATION)
        t = cute.arch.block_idx()[0]
        # Every writer orders its stores before the TMA proxy reads them.
        if cutlass.const_expr(publish):
            cute.arch.fence_proxy("async.global")
        self.sync.sync()
        if me.tid < 32:
            ptr = p.state.iterator + stage
            goal = arrive_group(ptr, me.tid, self.ctas)
            if cutlass.const_expr(stage == FFN_INPUT):
                t = self.first_tile(5)
                readers = self.owners[5]
            group = me.tid
            groups = writer_groups(writers)
            if cutlass.const_expr(split):
                groups = writer_groups(self.waves.early)
            elif cutlass.const_expr(stage == ACTIVATION and self.ctas == FULL_CTAS):
                # Gate/up writes from groups 0..7 and 13..18. Group 7 includes
                # four non-writers, which still arrive on every edge.
                leading = writer_groups(SHARED_CTAS)
                skip = writer_groups(MLP_CTAS) - leading
                group = cutlass.select_(me.tid < leading, me.tid, me.tid + skip)
                groups = writer_groups(FULL_CTAS) - skip
            if (t < readers) & (me.tid < groups):
                wait_for_group(ptr + group * COUNTER_STRIDE, goal)
            cute.arch.sync_warp()
            if cutlass.const_expr(publish):
                self.input_ready(stage == ACTIVATION)
            # Same publication epoch, second ready generation. Only the
            # Down owners have a matching wait in load_input.
            if cutlass.const_expr(split):
                last = writer_groups(self.ctas)
                if t < readers:
                    if (me.tid >= groups) & (me.tid < last):
                        wait_for_group(ptr + me.tid * COUNTER_STRIDE, goal)
                    cute.arch.sync_warp()
                    self.input_ready(True)
        elif cutlass.const_expr(stage == DOWN and self.lookahead != 0):
            self.prefetch_next(p, me.warp - 1, t - T)
        elif cutlass.const_expr(not self.mixed):
            warp = me.warp - 1
            if cutlass.const_expr(stage == ATTENTION):
                # CTAs without attention start first. Attention producers cover
                # a second, disjoint tranche only as their outputs retire.
                self.prefetch_gate_up(p, warp, t - FIRST_HELPER, 3, 2, 0)
                self.prefetch_gate_up(p, warp, t, 1, 34, 0)
            if cutlass.const_expr(stage == FFN_INPUT):
                self.prefetch_gate_up(p, warp, t - T, 3, 2, 4)
            if cutlass.const_expr(stage == ACTIVATION):
                t = self.first_tile(5)
                if t < MLP_CTAS:
                    with self.trace_region("prefetch.down"):
                        for j in cutlass.range(warp, 18, COMPUTE_WARPS - 1, unroll=1):
                            # Stagger 18 reads over the 144 tiles beyond the ring.
                            k = self.w.n + (j * 144 + (13 * t) % 144) // 18
                            with cute.arch.elect_one():
                                cute.prefetch(p.a.atoms[7], p.a.tiles[7][None, t, k])
        if cutlass.const_expr(not publish):
            # Both residuals read generic stores on all eight compute warps.
            self.sync.sync()

    @cute.jit
    def store(self, p: Params, me: Local, acc, accs, out, i: cutlass.Constexpr):
        # Each lane stores one feature across eight tokens.
        if cutlass.const_expr(i == 5 and self.factors[7] == 2):
            out = layer_quant.fp8_view(out)
        t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x8), Float32), p.acc_tile
        ).get_slice(me.tmem_row % 128)
        transposed = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[1, 0]))
        thr = p.mma.get_slice(0)
        if cutlass.const_expr(i == 5 and self.waves is not None):
            # The M128 MMA interleaves 16 gate and 16 up rows per warp.
            accs = [
                cute.make_tensor(accs[j // 2].iterator + (j % 2) * (16 << 16), p.acc_layout)
                for j in range(len(ACC_NAMES))
            ]
        tile = self.first_tile(i)
        if tile < self.owners[i]:
            with self.trace_region("tile"), acc.consume() as h:
                if cutlass.const_expr(i == 5 and self.waves is not None):
                    # Each warpgroup reads one gate/up pair. Group 0 also
                    # takes the third pair on the tail CTAs.
                    for n in cutlass.range_constexpr(I // H):
                        row = self.waves.tile(tile, n)
                        if (me.warp // 4 == n % 2) & ((n < 2) | self.waves.third(tile)):
                            if cutlass.const_expr(self.tile[1] > T):
                                self.store_blocks(p, me, transposed, accs, h.index, row, n)
                            else:
                                self.store_tile(p, t2r, thr, transposed, accs, h.index, row, n, i)
                elif me.warp < 4:
                    for n in cutlass.range_constexpr(I // H if i == 5 else 1):
                        row = tile + n * MLP_CTAS
                        self.store_tile(p, t2r, thr, transposed, accs, h.index, row, n, i)
        return acc

    @cute.jit
    def store_blocks(self, p: Params, me: Local, out, accs, slot, row, n: cutlass.Constexpr):
        # The M128 accumulator's gate and up halves both have contiguous columns.
        # Drain 16 at a time: keep only eight SwiGLU activations per thread live
        # across the W4A4 block reduction, independent of the number of slots.
        block = token_mma(M, T, tcgen05.OperandSource.SMEM)
        shape = block.partition_shape_C((M, T))
        layout = self.accumulator_layout(block, shape)
        t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x8), Float32),
            block.make_fragment_C(shape),
        ).get_slice(me.tmem_row % 128)
        for b in cutlass.range(self.batch, unroll=1):
            dst = cute.local_tile(out, (out.shape[0], T), (0, b))
            column = cute.assume(b * T, divby=T)
            src = [cute.make_tensor(a.iterator + column, layout) for a in accs]
            self.store_tile(p, t2r, block.get_slice(0), dst, src, slot, row, n, 5)

    @cute.jit
    def store_tile(
        self,
        p: Params,
        t2r,
        thr,
        transposed,
        accs,
        slot,
        row,
        n: cutlass.Constexpr,
        i: cutlass.Constexpr,
    ):
        c = cute.local_tile(transposed, (M, transposed.shape[1]), (row, 0))
        dst = t2r.partition_D(thr.partition_C(c))
        value = cute.make_rmem_tensor(dst.shape, Float32)
        other = cute.make_rmem_tensor(dst.shape, Float32)
        cute.copy(t2r, t2r.partition_S(accs[2 * n][None, None, None, slot]), value)
        if cutlass.const_expr(i == 5):
            cute.copy(
                t2r,
                t2r.partition_S(accs[2 * n + 1][None, None, None, slot]),
                other,
            )
        if cutlass.const_expr(self.factors[i] != 1):
            self.scale_result(value, p.scales[i], self.factors[i])
            if cutlass.const_expr(i == 5):
                self.scale_result(other, p.scales[6], self.factors[6])
        fp8_down = i == 5 and self.factors[7] == 2
        w4a4_down = i == 5 and self.factors[7] == 5
        if cutlass.const_expr(fp8_down or w4a4_down):
            results = cute.make_rmem_tensor(dst.shape, BFloat16)
        else:
            results = dst
        for j in cutlass.range_constexpr(cute.size(dst)):
            if cutlass.const_expr(i == 5):
                results[j] = swiglu(value[j], other[j])
            else:
                results[j] = BFloat16(value[j])
        if cutlass.const_expr(fp8_down):
            layer_quant.store_fp8(dst, results.load(), p.scales[7][0])
        elif cutlass.const_expr(w4a4_down):
            # Ld16x64bOp maps one warp's 16 even- or odd-token lanes to 16 contiguous features.
            layer_quant.store_nvfp4(dst, results.load(), p.scales[7][2], (1, 4, 8, 16))

    @cute.jit
    def scale_result(self, values, scales, factor: cutlass.Constexpr):
        if cutlass.const_expr(factor == 5):
            scale = scales[1][0] * scales[2][0]
            for j in cutlass.range_constexpr(cute.size(values)):
                values[j] = values[j] * scale
        else:
            for j in cutlass.range_constexpr(cute.size(values)):
                if cutlass.const_expr(factor == 2):
                    values[j] = values[j] * scales[0][0]
                values[j] = values[j] * scales[1][0]

    @cute.jit
    def prepare_batch(self, p: Params, me: Local):
        self.handoff(p, me, BATCH_QKV)
        q, k, v = p.scratch[2:5]
        layer_attention.prepare(
            me, q, k, v, p.keys, p.values, p.pos, p.freq, None, None,
            self.nq, self.nkv, self.fixed_tokens, self.eps, self.scale, p.rope,
        )  # fmt: skip
        self.handoff(p, me, Q_READY)

    @cute.jit
    def prepare(self, p: Params, me: Local, token, start, rotation):
        q, k, v = p.scratch[2:5]
        cta = cute.arch.block_idx()[0]
        # An attention task needs two groups of 8 half-head Q tiles. K and V
        # together fit one group. Gate has no input to normalization.
        first = 2 * (cta % 4)
        projected = p.state.iterator + PROJECTED
        ready = p.state.iterator + KV_READY
        self.sync.sync()
        goal = Uint32(0)
        if me.tid < 32:
            goal = arrive_group(projected, me.tid, self.ctas)
            if cta < ATTENTION_TASKS:
                if me.tid < 2:
                    wait_for_group(projected + (first + me.tid) * COUNTER_STRIDE, goal)
            elif (cta < FIRST_HELPER) & (me.tid == 0):
                wait_for_group(projected + KV_GROUP * COUNTER_STRIDE, goal)
            cute.arch.sync_warp()
        self.sync.sync()
        if cta < ATTENTION_TASKS:
            head = (cta % 4) * 8 + me.warp
            row = q[token, None]
            layer_attention._norm_rope(
                row,
                row,
                head,
                me.lane,
                start + token,
                p.freq,
                None,
                self.eps,
                self.scale,
                p.rope,
                rotation,
            )
            # Acquire K/V and gate before the local barrier that hands Q from
            # one warp per head to all eight split-KV warps of this CTA.
            if me.tid < 32:
                if me.tid < 2:
                    wait_for_group(
                        projected + (GATE_GROUP + first + me.tid) * COUNTER_STRIDE, goal
                    )
                if me.tid == 2:
                    wait_for_group(ready, goal)
                cute.arch.sync_warp()
            self.sync.sync()
        elif cta < FIRST_HELPER:
            head = (cta - ATTENTION_TASKS) // 2
            layer_attention._append_kv(
                me,
                k,
                v,
                p.keys,
                p.values,
                start,
                p.freq,
                None,
                self.eps,
                p.rope,
                token,
                head,
                rotation,
            )
            self.sync.sync()
            if me.tid == 0:
                cute.arch.atomic_add(ready, Int32(2), sem="release", scope="gpu")
        if cutlass.const_expr(not self.full):
            return None
        # Attention CTAs passed a barrier after writing Q; all CTAs arrive.
        q_goal = Uint32(0)
        if split_wide(start, p.window) & (me.tid < 32):
            q_goal = arrive_group(p.state.iterator + Q_READY, me.tid, self.ctas)
        return q_goal

    @cute.jit
    def attend_split(self, p: Params, me: Local, q_goal, start, out, scale_out):
        """Score key chunks on UNITS * splits CTAs, then merge on the attention CTAs.

        Attention CTAs acquired the gate and appended K/V in ``prepare``.
        """
        q, gate, partial = p.scratch[2], p.scratch[5], p.scratch[8]
        t = cute.arch.block_idx()[0]
        state = p.state.iterator
        # Always SPLITS here: split_wide leaves at least 128 tiles. The runtime count
        # serves smaller probes; folding it to a constant would change the PTX.
        splits = layer_attention.split_count(start, p.window, PARTS, SPLITS)
        partials = cute.make_tensor(
            cute.recast_ptr(partial.iterator, dtype=Float32),
            cute.make_layout(
                (
                    layer_attention.PARTIAL_ROW,
                    layer_attention.GROUP,
                    layer_attention.UNIT_TOKENS,
                    SPLITS,
                    UNITS,
                )
            ),
        )
        unit, split = t % UNITS, t // UNITS
        if split < splits:
            kv, part = unit // PARTS, unit % PARTS
            if cutlass.const_expr(self.tree):
                first, end = layer_attention.tree_split_keys(start, p.window, split, splits)
                paths = p.pos[1]
            else:
                first, end = layer_attention.split_keys(start, part, p.window, split, splits)
                paths = None
            if me.tid < 32:
                # The Q writers acquired the appended K/V before arriving.
                if me.tid < Q_GROUPS:
                    group = Q_GROUPS * part + me.tid
                    wait_for_group(state + Q_READY + group * COUNTER_STRIDE, q_goal)
                cute.arch.sync_warp()
            self.sync.sync()
            layer_attention.attend_split(
                me, q, p.keys, p.values, start, p.window, kv, part, first, end,
                self.buffer("DB"), partials[None, None, None, split, unit], self.sync.sync,
                paths=paths,
            )  # fmt: skip
        self.sync.sync()
        if me.tid < 32:
            goal = arrive_group(state + SPLIT_DONE, me.tid, self.ctas)
            if (t < ATTENTION_TASKS) & (
                me.tid < (UNITS * splits + COHORT_SIZE - 1) // COHORT_SIZE
            ):
                wait_for_group(state + SPLIT_DONE + me.tid * COUNTER_STRIDE, goal)
            cute.arch.sync_warp()
        self.sync.sync()
        if t < ATTENTION_TASKS:
            token, head = t // 4, (t % 4) * 8 + me.warp
            unit = head // layer_attention.GROUP * PARTS + token // layer_attention.UNIT_TOKENS
            layer_attention.merge_splits(
                me.lane, partials[None, None, None, None, unit], splits, token, head,
                gate[token, None], out[token, None], scale_out,
            )  # fmt: skip

    @cute.jit
    def attend_batch(self, p: Params, me: Local):
        """Keep each sequence's reduction tree independent of its peers' lengths.

        A full layer can take one 136-CTA wave per long slot. Its 17 splits
        never depend on the batch size. After a single join, one CTA per
        (token, eight heads) either merges its slot's splits or attends directly.
        """
        q, gate, out = p.scratch[2], p.scratch[5], p.scratch[6]
        db = self.buffer("DB")
        if cutlass.const_expr(not self.full):
            layer_attention.attend(
                me, q, p.keys, p.values, p.pos, gate, out, self.nq, self.nkv,
                self.fixed_tokens, p.window, False, db, self.sync.sync,
            )  # fmt: skip
            return
        t = cute.arch.block_idx()[0]
        partials = cute.make_tensor(
            cute.recast_ptr(p.scratch[8].iterator, dtype=Float32),
            cute.make_layout((layer_attention.PARTIAL_ROW, layer_attention.GROUP,
                              layer_attention.UNIT_TOKENS, SPLITS, UNITS, self.batch)),
        )  # fmt: skip
        # One graph must handle every mix of positions. Only the join is collective:
        # a short slot must not change its reduction when a peer grows. On GB300
        # the untaken path cost 0.6 us (110.4 to 111.0 us for a four-slot full
        # Meta NVFP4 layer, BF16 KV, 64 cached keys).
        longest = p.pos[0]
        for slot in cutlass.range_constexpr(1, self.batch):
            longest = cutlass.max(longest, p.pos[slot])
        if split_wide(longest, p.window):
            if t < UNITS * SPLITS:
                unit, split = t % UNITS, t // UNITS
                kv, part = unit // PARTS, unit % PARTS
                for slot in cutlass.range(self.batch, unroll=1):
                    start = p.pos[slot]
                    if split_wide(start, p.window):
                        first, end = layer_attention.split_keys(
                            start, part, p.window, split, SPLITS
                        )
                        layer_attention.attend_split(
                            me, cute.local_tile(q, (T, Q), (slot, 0)),
                            layer_attention._rows(p.keys, slot), layer_attention._rows(p.values, slot),
                            start, p.window, kv, part, first, end, db,
                            partials[None, None, None, split, unit, slot], self.sync.sync, True,
                        )  # fmt: skip
            self.handoff(p, me, SPLIT_DONE)
        for task in cutlass.range(t, ATTENTION_TASKS * self.batch, self.ctas, unroll=1):
            slot, token = task // ATTENTION_TASKS, task // 4
            if split_wide(p.pos[slot], p.window):
                head = (task % 4) * 8 + me.warp
                unit = (
                    head // layer_attention.GROUP * PARTS
                    + token % T // layer_attention.UNIT_TOKENS
                )
                layer_attention.merge_splits(
                    me.lane, partials[None, None, None, None, unit, slot], SPLITS, token, head,
                    gate[token, None], out[token, None], None,
                )  # fmt: skip
            else:
                layer_attention.attend(
                    me, q, p.keys, p.values, p.pos, gate, out, self.nq, self.nkv,
                    self.fixed_tokens, p.window, False, db, self.sync.sync, single_task=task,
                )  # fmt: skip

    @cute.jit
    def prepare_inputs(self, p: Params, me: Local, t):
        # Compute the rotation while MMA is still producing QKV. The 64 Q
        # owners prepare one head per warp; the next four append K and V.
        token = cutlass.select_(t < ATTENTION_TASKS, t // 4, (t % 2) * 8 + me.warp)
        start, _ = layer_attention._blocks(p.keys, p.pos, T)
        # Nested: a sliding layer's kernel must not trace the split path at all.
        if cutlass.const_expr(self.full):
            if split_wide(start, p.window):
                # Warm NVFP4 rows while QKV is in flight. The BF16 split fetches
                # its tiles on demand with cp.async instead of walking the history.
                if cutlass.const_expr(self.kv == NVFP4):
                    splits = layer_attention.split_count(start, p.window, PARTS, SPLITS)
                    if t < UNITS * splits:
                        first, end = layer_attention.split_keys(
                            start, t % PARTS, p.window, t // UNITS, splits
                        )
                        layer_attention.prefetch_split(
                            p.keys, p.values, (t % UNITS) // PARTS, first,
                            cutlass.min(end, start), me.tid,
                        )  # fmt: skip
            else:
                self.warm_window(p, me, t, token, start)
        else:
            self.warm_window(p, me, t, token, start)
        rotation = cute.make_rmem_tensor((2, 2), Float32)
        if (p.rope != 0) & (t < FIRST_HELPER):
            for j in cutlass.range_constexpr(2):
                position = start + layer_attention.depth(p.pos, token)
                c, s = layer_attention.rope_pair(position, p.freq, me.lane, j)
                rotation[j, 0], rotation[j, 1] = c, s
        return token, start, rotation

    @cute.jit
    def warm_window(self, p: Params, me: Local, t, token, start):
        # Warm the first 16-row stripe of each split while QKV is in flight.
        # Two tasks share a KV head; each pair of lanes covers one cache row.
        first = cutlass.max(Int32(0), window_first(start + token, p.window)) + me.warp * 16
        row = first + me.lane // 2
        # Only committed history, never the pending append.
        if (t < ATTENTION_TASKS) & (row < start):
            if cutlass.const_expr(self.kv == NVFP4):
                # A head's NVFP4 K or V row sits in one line: even lanes take K, odd V.
                ch = ((t // 2) % 2) * HEAD_DIM
                if me.lane % 2 == 0:
                    prefetch_nvfp4_row(p.keys[0][row, None], p.keys[1][row, None], ch, "L1")
                else:
                    prefetch_nvfp4_row(p.values[0][row, None], p.values[1][row, None], ch, "L1")
            else:
                col = ((t // 2) % 2) * HEAD_DIM + 64 * (me.lane % 2)
                for cache in (p.keys, p.values):
                    cute.arch.prefetch(
                        (cache[row, None].iterator + col).llvm_ptr, cache_level="L1"
                    )

    @cute.jit
    def attend_window(self, p: Params, me: Local, t, q, gate, attn, db, attn_scale, act, start,
                      paired: cutlass.Constexpr):  # fmt: skip
        """Attend over the window from the attention CTAs, with KVPair helpers if paired."""
        if cutlass.const_expr(paired):
            split = pairs(start, p.window)
            helper = split & (t >= FIRST_HELPER) & (t < FIRST_HELPER + ATTENTION_TASKS)
            task = cutlass.select_(helper, t - FIRST_HELPER, t)
            partials = cute.make_tensor(
                cute.recast_ptr(act.iterator, dtype=Float32),
                cute.make_layout((4, COMPUTE_THREADS, 2, ATTENTION_TASKS)),
            )
            pair = layer_attention.KVPair(
                task, split, helper, p.state.iterator + PAIR_FLAGS, partials
            )
        else:
            pair = None
        layer_attention.attend(
            me,
            q,
            p.keys,
            p.values,
            p.pos,
            gate,
            attn,
            32,
            2,
            T,
            p.window,
            False,
            db,
            self.sync.sync,
            attn_scale,
            pair,
        )

    # Each token CTA holds its residual across both adds. Distinct reduction
    # slots keep the two consecutive post-O norms from overwriting live data.
    @cute.jit
    def normalize(self, p, residual, weight, out, t, db, me, i: cutlass.Constexpr):
        value = layer_norm.weighted(residual, weight, self.eps, True, db, self.sync, me, 1)
        if cutlass.const_expr(self.factors[i] == 2):
            dst = layer_norm.stripe(layer_quant.fp8_view(out)[t, None], me)
            layer_quant.store_fp8(dst, value, p.scales[i][0])
        elif cutlass.const_expr(self.factors[i] == 5):
            # Each half-warp of stripe holds 16 contiguous columns of the normalized row.
            dst = layer_norm.stripe(out[t, None], me)
            layer_quant.store_nvfp4(dst, value, p.scales[i][2], (1, 2, 4, 8))
        else:
            layer_norm.stripe(out[t, None], me).store(value)

    @cute.jit
    def add(self, residual, weight, proj, t, db, me):
        stripe = layer_norm.stripe(proj[t, None], me)
        update = layer_norm.weighted(stripe, weight, self.post_eps, True, db, self.sync, me, 0)
        residual.store((residual.load().to(Float32) + update.to(Float32)).to(BFloat16))

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: Params, *, acc: Consumer, tmem: Tmem, me: Local):
        accs = [cute.make_tensor(tmem.ptr(name), p.acc_layout) for name in self.acc_names]
        db = self.buffer("DB")
        t = cute.arch.block_idx()[0]
        norm, proj, q, _, _, gate, attn, act = p.scratch[:8]
        before, ffn, after, final = p.norms
        shape = layer_norm.stripe(before, me).shape
        residual = cute.make_rmem_tensor(shape, BFloat16)
        post = cute.make_rmem_tensor(shape, BFloat16)
        pre = cute.make_rmem_tensor(shape, BFloat16)
        # Keep the shorter kernel for packed BF16 and W4 Q: even when the runtime
        # split is off, the larger body slows down short-prefix verification there.
        paired = self.mixed and not layer_quant.is_w4(self.factors[0])
        if cutlass.const_expr(paired):
            saved = cute.make_rmem_tensor(H // COMPUTE_THREADS // 2, Int32)
        else:
            saved = None
        with self.trace_region("input.norm"):
            if t < self.fixed_tokens:
                if cutlass.const_expr(self.independent):
                    # Leave the residual in x; carrying 26 channels through the
                    # mixed-length attention loop would spill them to local memory.
                    layer_norm.normalize(p.x, norm, before, self.eps, True, t, db, self.sync, me)
                else:
                    residual.store(layer_norm.stripe(p.x[t, None], me).load())
                    pre.store(layer_norm.stripe(before, me).load())
                    self.normalize(p, residual, pre, norm, t, db, me, 0)
                # Carry the same BF16 stripe in 13 registers instead of spilling
                # scalar residuals across the paired attention loop.
                if cutlass.const_expr(paired):
                    for i in cutlass.range_constexpr(H // COMPUTE_THREADS // 2):
                        saved[i] = pack_bf16x2(
                            Float32(residual[2 * i]), Float32(residual[2 * i + 1])
                        )
        with self.trace_region("handoff"):
            self.handoff(p, me, INPUT)
        with self.trace_region("qkv.gate"):
            if cutlass.const_expr(self.independent):
                token, start, rotation = None, None, None
            else:
                token, start, rotation = self.prepare_inputs(p, me, t)
            for i in cutlass.range_constexpr(4):
                acc = self.store(p, me, acc, accs, p.scratch[i + 2], i)
        with self.trace_region("qkv.prepare"):
            if cutlass.const_expr(self.independent):
                self.prepare_batch(p, me)
                q_goal = None
            else:
                q_goal = self.prepare(p, me, token, start, rotation)
        with self.trace_region("attention"):
            if cutlass.const_expr(self.factors[4] == 2):
                attn = layer_quant.fp8_view(attn)
                attn_scale = p.scales[4][0]
            else:
                attn_scale = None
            if cutlass.const_expr(self.independent):
                self.attend_batch(p, me)
            elif cutlass.const_expr(self.full):
                if split_wide(start, p.window):
                    self.attend_split(p, me, q_goal, start, attn, attn_scale)
                else:
                    self.attend_window(p, me, t, q, gate, attn, db, attn_scale, act, start, paired)
            else:
                self.attend_window(p, me, t, q, gate, attn, db, attn_scale, act, start, paired)
            if cutlass.const_expr(self.factors[4] == 5):
                self.sync.sync()
                if (t < ATTENTION_TASKS) & (me.tid < 64):
                    layer_quant.quantize_nvfp4_inplace(
                        attn[t // 4, None], (t % 4) * (8 * HEAD_DIM) + me.tid * 16, p.scales[4][2]
                    )
        with self.trace_region("handoff"):
            self.handoff(p, me, ATTENTION)
        if cutlass.const_expr(paired):
            residual = cute.recast_tensor(saved, BFloat16)
        with self.trace_region("out.proj"):
            if t < self.fixed_tokens:
                if cutlass.const_expr(self.independent):
                    residual.store(layer_norm.stripe(p.x[t, None], me).load())
                post.store(layer_norm.stripe(after, me).load())
            acc = self.store(p, me, acc, accs, proj, 4)
        with self.trace_region("handoff"):
            self.handoff(p, me, OUTPUT)
        with self.trace_region("residual.norm"):
            if t < self.fixed_tokens:
                pre.store(layer_norm.stripe(ffn, me).load())
                self.add(residual, post, proj, t, db, me)
                self.normalize(p, residual, pre, norm, t, db, me, 5)
                if cutlass.const_expr(self.independent):
                    layer_norm.stripe(p.x[t, None], me).store(residual.load())
        with self.trace_region("handoff"):
            self.handoff(p, me, FFN_INPUT)
        with self.trace_region("mlp.gate_up"):
            acc = self.store(p, me, acc, accs, act, 5)
        with self.trace_region("handoff"):
            self.handoff(p, me, ACTIVATION)
        with self.trace_region("mlp.down"):
            if t < self.fixed_tokens:
                post.store(layer_norm.stripe(final, me).load())
            acc = self.store(p, me, acc, accs, proj, 7)
        with self.trace_region("handoff"):
            self.handoff(p, me, DOWN)
        with self.trace_region("residual.out"):
            if t < self.fixed_tokens:
                if cutlass.const_expr(self.independent):
                    residual.store(layer_norm.stripe(p.x[t, None], me).load())
                self.add(residual, post, proj, t, db, me)
                layer_norm.stripe(p.x[t, None], me).store(residual.load())
                if p.tap >= 0:
                    layer_norm.stripe(p.taps[t, p.tap, None], me).store(residual.load())
        return acc

    def weight_tiles(self, src: cute.Tensor, rows: int, cols: int) -> cute.Tensor:
        # A physical 64 x 256 weight block contains two consecutive K128 stages.
        # TMA sees one long column-major 64-row matrix. Restore the logical M,K
        # grid on the source view, shared by demand loads and all L2 hints.
        blocks = rows // M
        order = cute.make_layout((blocks, (2, cols // (2 * K))), stride=(2, (1, 2 * blocks)))
        rest = cute.composition(src.layout[2], order)
        return cute.make_tensor(src.iterator, cute.make_layout([src.layout[0], rest[0], rest[1]]))

    def extra_layouts(self):
        return {}

    def accumulator_layout(self, mma, shape):
        return mma.make_fragment_C(cute.append(shape, self.acc.n)).layout

    def packed_operands(self, matrices, scales):
        return ()

    @cute.kernel
    def kernel(
        self,
        mma,
        a_layout,
        b_layout,
        a_atoms,
        a_sources,
        b_atoms,
        b_sources,
        down,
        norms,
        x,
        scratch,
        keys,
        values,
        pos,
        freq,
        state,
        window,
        rope,
        taps,
        tap,
        has_next,
        scales,
        packed,
    ):
        layouts = {
            **({"A": a_layout} if self.direct_stages else {}),
            "B": b_layout,
            "DB": cute.make_layout(layer_attention.SPLIT_FLOATS),
            **self.extra_layouts(),
        }
        if cutlass.const_expr(self.w4_down):
            layouts["Down"] = down[2]
        self.begin_roles(layouts=layouts)
        thr = mma.get_slice(0)
        a_operand = None
        if cutlass.const_expr(bool(self.direct)):
            a = self.buffer("A")
            a_parts = [
                tma_partition_tiles(
                    atom,
                    a,
                    thr.partition_A(
                        cute.local_tile(src, self.tile, (None, None, None), proj=(1, None, 1))
                    ),
                )
                for atom, src in zip(a_atoms, a_sources)
            ]
            a_operand = Operands(
                a_atoms,
                tuple(src for _, src in a_parts)
                if self.mixed
                else tuple(
                    self.weight_tiles(src, *shape)
                    for (_, src), shape in zip(
                        a_parts, SHAPES + SHAPES[: self.lookahead], strict=True
                    )
                ),
                StageView(a_parts[0][0], axis=1),
                StageView(mma.make_fragment_A(a), axis=3),
            )
        b = self.buffer("B")
        b_parts = [
            tma_partition_tiles(
                atom,
                b,
                thr.partition_B(
                    cute.local_tile(src, self.tile, (None, None, None), proj=(None, 1, 1))
                ),
                multicast=self.cluster.multicast("m"),
            )
            for atom, src in zip(b_atoms, b_sources)
        ]
        down_operand = None
        if cutlass.const_expr(self.w4_down):
            da, ds, _ = down
            db = self.buffer("Down")
            dest, src = tma_partition_tiles(
                da,
                db,
                thr.partition_B(
                    cute.local_tile(ds, self.down_tile, (None, None, None), proj=(None, 1, 1))
                ),
            )
            down_operand = Operands(
                (da,), (src,), StageView(dest, axis=1), StageView(mma.make_fragment_B(db), axis=3)
            )
        shape = mma.partition_shape_C(self.tile[:2])
        self.run_roles(
            Params(
                a_operand,
                Operands(
                    b_atoms,
                    tuple(s for _, s in b_parts),
                    StageView(b_parts[0][0], axis=1),
                    StageView(mma.make_fragment_B(b), axis=3),
                ),
                down_operand,
                mma,
                mma.make_fragment_C(shape),
                self.accumulator_layout(mma, shape),
                norms,
                x,
                scratch,
                keys,
                values,
                pos,
                freq,
                state,
                window,
                rope,
                taps,
                tap,
                has_next,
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
        keys: cute.Tensor | tuple,  # BF16, or NVFP4 (codes, scales)
        values: cute.Tensor | tuple,
        pos: cute.Tensor | tuple,
        freq: cute.Tensor,
        state: cute.Tensor,
        window: Int32,
        rope: Int32,
        taps: cute.Tensor,
        tap: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.lookahead != 0):
            weights, lookahead, has_next = weights
        else:
            lookahead, has_next = (), Int32(0)
        if cutlass.const_expr(self.mixed):
            matrices, scales = weights
        else:
            matrices, scales = weights, ()
        mma = token_mma(
            M,
            self.fixed_tokens,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K if self.mixed else OperandMajorMode.MN,
        )
        if cutlass.const_expr(self.direct_stages):
            a = sm100.make_smem_layout_a(mma, self.tile, BFloat16, self.w.n)
        else:
            a = None
        b = sm100.make_smem_layout_b(mma, self.tile, BFloat16, self.b.n)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        a_parts = []
        direct = tuple(matrices[i] for i in self.direct)
        for v in direct + lookahead:
            if cutlass.const_expr(self.mixed):
                source = v
            else:
                source = cute.make_tensor(v.iterator, cute.make_layout((M, cute.size(v) // M)))
            a_parts.append(
                cute.nvgpu.make_tiled_tma_atom_A(
                    op, source, cute.select(a, mode=[0, 1, 2]), self.tile, mma
                )
            )
        bop = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
        vmnk = self.cluster.layout_vmnk().shape
        down = None
        activations = (scratch[0], scratch[6], scratch[7])
        if cutlass.const_expr(self.w4_down):
            activations = activations[:2]
            layout = sm100.make_smem_layout_b(mma, self.down_tile, BFloat16, self.w.n)
            da, ds = cute.nvgpu.make_tiled_tma_atom_B(
                op, scratch[7], cute.select(layout, mode=[0, 1, 2]), self.down_tile, mma
            )
            down = (da, ds, layout)
        b_parts = [
            cute.nvgpu.make_tiled_tma_atom_B(
                bop, v, cute.select(b, mode=[0, 1, 2]), self.tile, mma, vmnk
            )
            for v in activations
        ]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma,
            a,
            b,
            tuple(c for c, _ in a_parts),
            tuple(v for _, v in a_parts),
            tuple(c for c, _ in b_parts),
            tuple(v for _, v in b_parts),
            down,
            norms,
            x,
            scratch,
            keys,
            values,
            pos,
            freq,
            state,
            window,
            rope,
            taps,
            tap,
            has_next,
            scales,
            self.packed_operands(matrices, scales),
        ).launch(
            **self.launch_config(grid=(self.ctas, 1, 1)),
            cooperative=True,
            stream=stream,
        )
