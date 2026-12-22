"""Glimmer BF16 and W4A16_NVFP4 projection tiles for the MLP and DFlash context encoder.

The portable path owns 32 output channels for the whole token block. Warp 8 streams 32 x 256
weight tiles (or 32 x 1024 packed NVFP4 columns) through one ring, alternating gate and up on
each K step. Warps 0..7 reuse each input fragment for both projections and each weight fragment
for each 8-token MMA group. W4 tiles pair two 32-row tiles per work item. The test probe isolates the same dense_tile operations that the
fused layer uses for SwiGLU and down.
The context encoder instead projects concatenated taps, then joins compute warps
across the cooperative grid so one CTA can normalize each complete output row.
"""

import math
from dataclasses import dataclass

import cutlass
import torch
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    StaticPersistent,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.glimmer import layer_norm, layer_quant, modelopt
from mega_decode.glimmer.dflash import DFlash2Weights
from mega_decode.glimmer.dflash_config import DFlash2Config
from mega_decode.glimmer.layer_params import ProjectionParams
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    MMA_N,
    ROWS,
    STAGE_BYTES,
    STRICT_CHECKS,
    TILE_K,
)
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.formats import NVFP4 as NVFP4_FMT
from mega_decode.megakernel.grid_sync import grid_sync
from mega_decode.megakernel.multi_gemv import (
    dense_tile,
    finish,
    lane_units,
    mma_unit,
    tile_rows,
)
from mega_decode.megakernel.quant_gemv import e4m3_scale, nvfp4_bf16x8
from mega_decode.megakernel.regmath import load_frag, load_words16
from mega_decode.megakernel.ring import (
    box_layout,
    load_boxes,
    tma_partition,
)


@cute.jit
def _nvfp4_tile64(w, x, out, tile, groups: cutlass.Constexpr, params, db, sync, me):
    """Project two adjacent 32-row W4A16 NVFP4 tiles while reusing each activation load."""
    wp = layer_quant.weight_packing(4)
    quarter = me.warp // 2
    r0, r1 = tile_rows(me.warp, me.lane, NVFP4_FMT)
    units = lane_units(quarter, me.lane)
    tokens = x.shape[0]
    rows = [cutlass.min(g * MMA_N + me.lane // 4, tokens - 1) for g in range(groups)]
    acc = [[[Float32(0)] * 4 for _ in rows] for _ in range(2)]
    chunks = x.shape[1] // TILE_K
    block_scale, global_scale = params[0]
    for k in cutlass.range(cute.ceil_div(chunks, wp), unroll=1):
        indices = [cutlass.min(k * wp + j, chunks - 1) for j in range(wp)]
        with w.consume() as s0:
            boxes0 = s0.view("WS")
            with w.consume() as s1:
                boxes1 = s1.view("WS")
                for j in cutlass.range_constexpr(wp):
                    chunk = indices[j]
                    xs = [
                        [
                            load_words16(x[rows[g], None], chunk * TILE_K + units[u] * 8)
                            for g in range(groups)
                        ]
                        for u in range(2)
                    ]
                    for half in cutlass.range_constexpr(2):
                        boxes = boxes0 if cutlass.const_expr(half == 0) else boxes1
                        row_base = (2 * tile + half) * ROWS
                        a = [[], []]
                        for ri in cutlass.range_constexpr(2):
                            r = (r0, r1)[ri]
                            byte = block_scale[row_base + r, chunk * 16 + units[0] // 2]
                            scale = e4m3_scale(byte)
                            raw = cute.recast_tensor(
                                load_frag(boxes[r, None, j], units[0] * 2, 4), Int32
                            )
                            for u in cutlass.range_constexpr(2):
                                a[u].append(nvfp4_bf16x8(raw[u], scale))
                        for u in cutlass.range_constexpr(2):
                            for g in cutlass.range_constexpr(groups):
                                acc[half][g] = mma_unit(acc[half][g], a[u][0], a[u][1], xs[u][g])
    gscale = global_scale[0]
    for half in cutlass.range_constexpr(2):
        col = (2 * tile + half) * ROWS + me.tid // MMA_N
        for g in cutlass.range_constexpr(groups):
            v = finish(acc[half][g], db, sync, me.warp, me.lane, me.tid, NVFP4_FMT) * gscale
            t = g * MMA_N + me.tid % MMA_N
            if t < tokens:
                out[t, col] = BFloat16(v)
    return w


def block_groups(rows: int, max_groups: int) -> int:
    """Balance the rows over the fewest K walks that fit the register budget."""
    blocks = math.ceil(rows / (max_groups * MMA_N))
    return math.ceil(rows / (blocks * MMA_N))


@cute.jit
def _row_block(tensor, block, rows: cutlass.Constexpr):
    start = block * rows
    count = cutlass.min(rows, tensor.shape[0] - start)
    layout = cute.make_layout((count, tensor.shape[1]), stride=tensor.stride)
    return cute.make_tensor(tensor[start, None].iterator, layout)


@dataclass(frozen=True)
class _ProjectionParams(ProjectionParams):
    scales: tuple


class Projection(WarpSpecialized):
    """K walks over the gate/up pair or the down matrix, one per block of up to ``groups`` x 8
    tokens, in F.linear order."""

    fixed_tokens = None
    scratch_align = 16

    def __init__(
        self,
        rows: int,
        cols: int,
        groups: int,
        gate_up: bool,
        stages: int,
        norm_eps: float | None = None,
        factor: int = 1,
    ):
        self.norm_eps = norm_eps
        self.rows, self.cols, self.groups = rows, cols, groups
        self.gate_up = gate_up
        self.factor = factor
        # W4 runs only as paired 64-row tiles (_nvfp4_tile64), with no gate/up pair.
        if factor != 1 and (factor != 4 or gate_up or rows % (2 * ROWS)):
            raise ValueError("Projection supports BF16 tiles or W4A16 NVFP4 down/FC pairs only")
        self.paired = factor == 4
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("WS", BFloat16, align=1024)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"WS": weights})
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.work = WorkStream(schedule=StaticPersistent())

    def get_name(self) -> str:
        kind = "gate_up" if self.gate_up else "down"
        if self.norm_eps is not None:
            kind = "commit_context"
        fmt = "_nvfp4" if self.paired else ""
        return f"glimmer_{kind}{fmt}_m{self.rows}_k{self.cols}_g{self.groups}_s{self.w.n}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: _ProjectionParams, *, w: Producer, work: WorkCursor):
        w = w.views(WS=p.dest)
        k_stages = cute.ceil_div(self.cols // TILE_K, layer_quant.weight_packing(self.factor))
        while work.valid:
            tile, _, _ = work.item
            for k in cutlass.range(k_stages, unroll=1):
                if cutlass.const_expr(self.paired):
                    for half in cutlass.range_constexpr(2):
                        w = load_boxes(w, p.atoms[0], p.tiles[0], 2 * tile + half, k, 1, "WS")
                else:
                    for atom, tiles in zip(p.atoms, p.tiles):
                        w = load_boxes(w, atom, tiles, tile, k, 1, "WS")
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: _ProjectionParams, *, w: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            tile, block, _ = work.item
            x = _row_block(p.x, block, self.groups * MMA_N)
            out = _row_block(p.out, block, self.groups * MMA_N)
            if cutlass.const_expr(self.factor == 1):
                w = dense_tile(
                    w,
                    x,
                    out,
                    tile,
                    self.groups,
                    self.gate_up,
                    self.buffer("DB"),
                    self.sync,
                    me,
                )
            else:
                w = _nvfp4_tile64(
                    w, x, out, tile, self.groups, p.scales, self.buffer("DB"), self.sync, me
                )
            work.advance()
        if cutlass.const_expr(self.norm_eps is not None):
            weight, state = p.norm
            grid_sync(state, self.sync, me.tid)
            for token in cutlass.range(
                cute.arch.block_idx()[0], p.out.shape[0], cute.arch.grid_dim()[0], unroll=1
            ):
                layer_norm.normalize(
                    p.out,
                    p.out,
                    weight,
                    self.norm_eps,
                    False,
                    token,
                    self.buffer("DB"),
                    self.sync,
                    me,
                )
        return w, work

    @cute.kernel
    def kernel(self, atoms, sources, scales, x, out, norm, bound):
        self.begin_roles(
            work=bound,
            layouts={"WS": box_layout(self.w.n), "DB": cute.make_layout(DBUF_FLOATS)},
        )
        parts = [
            tma_partition(atom, self.buffer("WS"), src, (ROWS, BOX))
            for atom, src in zip(atoms, sources)
        ]
        stage = parts[0][0]
        dest = StageView(stage, axis=cute.rank(stage) - 1)
        self.run_roles(
            _ProjectionParams(atoms, tuple(p[1] for p in parts), dest, x, out, norm, scales)
        )

    @cute.jit
    def __call__(
        self,
        weights: tuple,
        x: cute.Tensor,
        outputs: tuple,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.factor != 1):
            matrices, scales = weights
        else:
            matrices, scales = weights, ()
        parts = [layer_quant.projection_atom(w) for w in matrices]
        tile_rows_per_item = 2 * ROWS if self.paired else ROWS
        blocks = cute.ceil_div(x.shape[0], self.groups * MMA_N)
        bound = self.work.bind((self.rows // tile_rows_per_item, blocks, 1), max_ctas=ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
            scales,
            x,
            outputs[0],
            outputs[1:],
            bound,
        ).launch(**self.launch_config(bound), cooperative=self.norm_eps is not None, stream=stream)


def bind_commit(
    projections: tuple[modelopt.Projection, ...], device: torch.device
) -> tuple[int, tuple]:
    """Bind a homogeneous FC or K/V group without repacking checkpoint storage."""
    if all(isinstance(p, torch.Tensor) for p in projections):
        matrices, scales = projections, ()
    elif all(isinstance(p, modelopt.NVFP4) and p.input_scale is None for p in projections):
        matrices = tuple(p.weight.view(torch.bfloat16) for p in projections)
        scales = tuple(
            (p.weight_scale.view(torch.uint8), p.weight_scale_2.view(1)) for p in projections
        )
        if any(block.data_ptr() % 16 for block, _ in scales):
            raise ValueError("expected aligned NVFP4 block scales")
    else:
        raise ValueError("DFlash commit requires all BF16 or all W4A16_NVFP4 projections")
    if any(
        m.dtype != torch.bfloat16
        or m.device != device
        or not m.is_contiguous()
        or m.data_ptr() % 16
        for m in matrices
    ):
        raise ValueError(f"expected aligned contiguous projection storage on {device}")
    return (4, (matrices, scales)) if scales else (1, matrices)


def projection_signature(rows: int, cols: int, count: int, factor: int) -> tuple:
    shape = (rows, cols)
    if factor == 1:
        return tuple(make_fake_compact_tensor(BFloat16, shape) for _ in range(count))
    return layer_quant.signature((shape,) * count, (factor,) * count)


@jit_cache
def compile_projection(op: WarpSpecialized, gpu_arch: str):
    tokens = op.fixed_tokens or cute.sym_int()
    outputs = (make_fake_compact_tensor(BFloat16, (tokens, op.rows)),)
    if op.norm_eps is not None:
        outputs += (
            make_fake_compact_tensor(BFloat16, (op.rows,)),
            make_fake_compact_tensor(Int32, (1,)),
        )
    count = 2 if op.gate_up else 1
    return compile_tvm_ffi(
        op,
        projection_signature(op.rows, op.cols, count, getattr(op, "factor", 1)),
        make_fake_compact_tensor(BFloat16, (tokens, op.cols), assumed_align=op.scratch_align),
        outputs,
        Int32(1),
        gpu_arch=gpu_arch,
    )


def context_supported(config: DFlash2Config, rows: int) -> bool:
    """Whether ``CommitContext`` projects ``rows`` context rows of this assistant: tiled
    widths, and offsets into its FC weight and rows that fit int32."""
    h = config.hidden_size
    k = len(config.target_layer_ids) * h
    return rows >= 1 and h % TILE_K == 0 and k % TILE_K == 0 and max(h, rows) * k < 2**31


class CommitContext:
    """Project the verifier's [tokens, taps, hidden] into reusable normalized BF16 rows."""

    def __init__(self, model: DFlash2Weights, tokens: int, *, sequences: int = 1):
        rows = sequences * tokens
        config = model.config
        if not context_supported(config, rows):
            raise ValueError("DFlash context projection requires tiled widths and int32 offsets")
        h = config.hidden_size
        taps = len(config.target_layer_ids)
        k = taps * h
        device = model.fc.device
        self.norm = model.hidden_norm
        if self.norm.device != device or self.norm.data_ptr() % 16:
            raise ValueError(f"expected aligned context norm on {device}")
        factor, self._weights = bind_commit((model.fc,), device)
        hw = hardware(device)
        self.gpu_arch, self.ctas = hw.gpu_arch, hw.sms
        if factor == 1 and hw.b200_class and (sequences, tokens, h, k) == (1, 16, 6656, 33280):
            from .draft_sm100 import ContextKernel

            self.op = ContextKernel.get_or_build(config.rms_norm_eps, **STRICT_CHECKS)
        else:
            # Paired W4 tiles keep two sets of accumulators live. SM100 spills
            # above five paired or nine dense groups; GB10 can spill at four.
            max_groups = 5 if factor == 4 else 9
            self.op = Projection.get_or_build(
                h,
                k,
                block_groups(rows, max_groups if hw.tcgen05 else 3),
                False,
                6 if hw.tcgen05 else 2,
                config.rms_norm_eps,
                factor=factor,
                **STRICT_CHECKS,
            )
        self.state = torch.zeros(1, device=device, dtype=torch.int32)
        self.out = self.norm.new_empty((rows, h))
        self.shape = rows, taps, h
        # A 16-byte offset slice meets the portable ABI, but not the B200
        # kernel's 32-byte vector loads. Reserve its staging space before capture.
        self.aligned = self.out.new_empty((rows, k)) if self.op.scratch_align > 16 else None

    def kernels(self) -> list[tuple]:
        return [(compile_projection, self.op, self.gpu_arch)]

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        if (
            features.shape != self.shape
            or features.dtype != torch.bfloat16
            or features.device != self.out.device
            or not features.is_contiguous()
            or features.data_ptr() % 16
        ):
            raise ValueError(
                f"expected aligned contiguous BF16 features {self.shape} on {self.out.device}"
            )
        rows = features.flatten(1)
        if rows.data_ptr() % self.op.scratch_align:
            rows = self.aligned.copy_(rows)
        compile_projection(self.op, self.gpu_arch)(
            self._weights, rows, (self.out, self.norm, self.state), self.ctas
        )
        return self.out
