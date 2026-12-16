"""Glimmer BF16 projection tiles for the MLP and DFlash context encoder.

The portable path owns 32 output channels for the whole token block. Warp 8 streams 32 x 256
weight tiles through one ring, alternating gate and up on each K step. Warps 0..7
reuse each input fragment for both projections and each weight fragment for up to two
8-token MMAs. The test probe isolates the same dense_tile operations that the
fused layer uses for SwiGLU and down.
The context encoder instead projects concatenated taps, then joins compute warps
across the cooperative grid so one CTA can normalize each complete output row.
"""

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

from mega_decode.glimmer import layer_norm
from mega_decode.glimmer.layer_params import ProjectionParams
from mega_decode.glimmer.layer_sync import grid_sync
from mega_decode.glimmer.packing import b200_class
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    MMA_N,
    ROWS,
    STAGE_BYTES,
    TILE_K,
)
from mega_decode.megakernel.launch import device_gpu_arch
from mega_decode.megakernel.multi_gemv import dense_tile
from mega_decode.megakernel.ring import (
    box_layout,
    load_boxes,
    swizzled_atom,
    tma_partition,
)


class Projection(WarpSpecialized):
    """One K walk over the gate/up pair or the down matrix, in F.linear order."""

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
    ):
        self.norm_eps = norm_eps
        self.rows, self.cols, self.groups = rows, cols, groups
        self.gate_up = gate_up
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
        return f"glimmer_{kind}_m{self.rows}_k{self.cols}_g{self.groups}_s{self.w.n}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: ProjectionParams, *, w: Producer, work: WorkCursor):
        w = w.views(WS=p.dest)
        while work.valid:
            tile, _, _ = work.item
            for k in cutlass.range(self.cols // TILE_K, unroll=1):
                for atom, tiles in zip(p.atoms, p.tiles):
                    w = load_boxes(w, atom, tiles, tile, k, 1, "WS")
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: ProjectionParams, *, w: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            tile, _, _ = work.item
            w = dense_tile(
                w, p.x, p.out, tile, self.groups, self.gate_up, self.buffer("DB"), self.sync, me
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
    def kernel(self, atoms, sources, x, out, norm, bound):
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
        self.run_roles(ProjectionParams(atoms, tuple(p[1] for p in parts), dest, x, out, norm))

    @cute.jit
    def __call__(
        self,
        weights: tuple,
        x: cute.Tensor,
        outputs: tuple,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        parts = [swizzled_atom(w) for w in weights]
        bound = self.work.bind((self.rows // ROWS, 1, 1), max_ctas=ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
            x,
            outputs[0],
            outputs[1:],
            bound,
        ).launch(**self.launch_config(bound), cooperative=self.norm_eps is not None, stream=stream)


@jit_cache
def compile_projection(op: WarpSpecialized, gpu_arch: str):
    tokens = op.fixed_tokens or cute.sym_int()
    outputs = (make_fake_compact_tensor(BFloat16, (tokens, op.rows)),)
    if op.norm_eps is not None:
        outputs += (
            make_fake_compact_tensor(BFloat16, (op.rows,)),
            make_fake_compact_tensor(Int32, (1,)),
        )
    return compile_tvm_ffi(
        op,
        tuple(
            make_fake_compact_tensor(BFloat16, (op.rows, op.cols))
            for _ in range(2 if op.gate_up else 1)
        ),
        make_fake_compact_tensor(BFloat16, (tokens, op.cols), assumed_align=op.scratch_align),
        outputs,
        Int32(1),
        gpu_arch=gpu_arch,
    )


class CommitContext:
    """Project the verifier's [tokens, taps, hidden] into reusable normalized BF16 rows."""

    def __init__(self, encoder, tokens: int):
        self.weight = encoder.fc.weight
        self.norm = encoder.output_norm_enc.weight
        h, k = self.weight.shape
        device = self.weight.device
        if h % TILE_K or k % TILE_K or h * k >= 2**31:
            raise ValueError("DFlash context projection requires tiled widths and int32 offsets")
        self.gpu_arch = device_gpu_arch(device)
        self.ctas = torch.cuda.get_device_properties(device).multi_processor_count
        if b200_class(device) and (tokens, h, k) == (16, 6656, 33280):
            from .draft_sm100 import ContextKernel

            self.op = ContextKernel.get_or_build(
                encoder.output_norm_enc.variance_epsilon, alias_check="strict"
            )
        else:
            self.op = Projection.get_or_build(
                h,
                k,
                (tokens + MMA_N - 1) // MMA_N,
                False,
                2,
                encoder.output_norm_enc.variance_epsilon,
                alias_check="strict",
            )
        self.state = torch.zeros(1, device=device, dtype=torch.int32)
        self.out = self.weight.new_empty((tokens, h))

    def kernels(self):
        return [(compile_projection, self.op, self.gpu_arch)]

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        rows = features.flatten(1)
        if rows.data_ptr() % self.op.scratch_align:
            if rows.data_ptr() % 16:
                raise ValueError("DFlash context rows must be 16-byte aligned")
            # A contiguous offset view can satisfy the portable ABI but not
            # the B200 kernel's wider loads. Allocator-backed taps need no copy.
            rows = rows.clone()
        compile_projection(self.op, self.gpu_arch)(
            (self.weight,), rows, (self.out, self.norm, self.state), self.ctas
        )
        return self.out
