"""One cooperative Warpdrive launch per Glimmer decoder or DFlash noise layer.

The portable kernel uses eight compute warps and one weight producer. B200
uses separate target and draft schedules for the full block. In each case the
weight producer runs ahead across phases, independent of activation barriers.
No helper launches a kernel. The residual is updated in place; save taps before reuse.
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
    Tma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute

# Register CUDA launch errors with TVM-FFI even on a fresh-process disk cache hit.
from cutlass.cutlass_dsl.tvm_ffi_provider import CUDADialectError
from transformers import MuseGlimmerAssistantConfig, MuseGlimmerTextConfig

from mega_decode.glimmer import layer_attention, layer_norm, ref
from mega_decode.glimmer.layer_params import LayerParams
from mega_decode.glimmer.layer_sync import grid_sync
from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.megakernel.code_prefetch import compile_with_prefetch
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


class LayerKernel(WarpSpecialized):
    fixed_tokens = None
    lookahead = 0
    scratch_align = 16
    state_words = 1

    def __init__(
        self,
        h: int,
        m: int,
        nq: int,
        nkv: int,
        groups: int,
        draft: bool,
        eps: float,
        post_eps: float,
        scale: float,
        stages: int,
        k_unroll: int,
        split_kv: bool,
    ):
        self.h, self.m, self.nq, self.nkv = h, m, nq, nkv
        self.groups, self.draft = groups, draft
        self.eps, self.post_eps, self.scale = eps, post_eps, scale
        q, kv = nq * 128, nkv * 128
        self.outputs = (q, kv, kv) if draft else (q, kv, kv, q)
        self.shapes = tuple((width, h) for width in self.outputs) + (
            (h, q),
            (m, h),
            (m, h),
            (h, m),
        )
        # Deal Q, K, V and gate as one round-robin sequence. Each offset is the
        # distance from that matrix's first tile to the end of the sequence.
        self.offsets = tuple(sum(self.outputs[i:]) // ROWS for i in range(len(self.shapes)))
        self.k_unroll = k_unroll
        self.split_kv = split_kv
        self.db_floats = layer_attention.SPLIT_FLOATS if split_kv else DBUF_FLOATS
        self.widths = (h, h, *self.outputs, q, m)
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("WS", BFloat16, align=1024)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"WS": weights})
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self):
        kind = "draft" if self.draft else "target"
        return f"glimmer_layer_{kind}_h{self.h}_m{self.m}_g{self.groups}_s{self.w.n}"

    @cute.jit
    def first_tile(self, offset: cutlass.Constexpr):
        tile = cute.arch.block_idx()[0]
        if cutlass.const_expr(offset != 0):
            tile = (tile + offset) % cute.arch.grid_dim()[0]
        return tile

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: LayerParams, *, w: Producer):
        w = w.views(WS=p.dest)
        for i in cutlass.range_constexpr(len(self.shapes)):
            # The two SwiGLU matrices share an input fragment and alternate in the ring.
            if cutlass.const_expr(i != len(self.shapes) - 2):
                count = 2 if i == len(self.shapes) - 3 else 1
                rows, cols = self.shapes[i]
                for tile in cutlass.range(
                    self.first_tile(self.offsets[i]),
                    rows // ROWS,
                    cute.arch.grid_dim()[0],
                    unroll=1,
                ):
                    with self.trace_region("tile"):
                        for k in cutlass.range(cols // TILE_K, unroll=1):
                            for j in cutlass.range_constexpr(count):
                                w = load_boxes(w, p.atoms[i + j], p.tiles[i + j], tile, k, 1, "WS")
        return w

    @cute.jit
    def project(
        self, w, me, x, out, gate_up: cutlass.Constexpr = False, offset: cutlass.Constexpr = 0
    ):
        for tile in cutlass.range(
            self.first_tile(offset), out.shape[1] // ROWS, cute.arch.grid_dim()[0], unroll=1
        ):
            with self.trace_region("tile"):
                w = dense_tile(
                    w,
                    x,
                    out,
                    tile,
                    self.groups,
                    gate_up,
                    self.buffer("DB"),
                    self.sync,
                    me,
                    self.k_unroll,
                )
        return w

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: LayerParams, *, w: Consumer, me: Local):
        x = p.x
        tokens = x.shape[0]
        db = self.buffer("DB")
        norm, proj, q, k, v = p.scratch[:5]
        attn, act = p.scratch[-2:]
        before, ffn, third, fourth = p.norms
        if cutlass.const_expr(self.draft):
            q_norm, k_norm = third, fourth
            after, final, gate = None, None, None
        else:
            after, final = third, fourth
            gate = p.scratch[5]
            q_norm, k_norm = None, None
        tid = me.tid
        t = cute.arch.block_idx()[0]
        with self.trace_region("input.norm"):
            if t < tokens:
                layer_norm.normalize(
                    x, norm, before, self.eps, not self.draft, t, db, self.sync, me
                )
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("qkv.gate"):
            for i in cutlass.range_constexpr(len(self.outputs)):
                w = self.project(w, me, norm, p.scratch[2 + i], offset=self.offsets[i])
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("qkv.prepare"):
            layer_attention.prepare(
                me,
                q,
                k,
                v,
                p.keys,
                p.values,
                p.pos,
                p.freq,
                q_norm,
                k_norm,
                self.nq,
                self.nkv,
                tokens,
                self.eps,
                self.scale,
                p.rope,
            )
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("attention"):
            layer_attention.attend(
                me,
                q,
                p.keys,
                p.values,
                p.pos,
                gate,
                attn,
                self.nq,
                self.nkv,
                tokens,
                p.window,
                self.draft,
                db if cutlass.const_expr(self.split_kv) else None,
                self.sync.sync if cutlass.const_expr(self.split_kv) else None,
            )
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("out.proj"):
            w = self.project(w, me, attn, proj)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.norm"):
            if t < tokens:
                layer_norm.residual(
                    x, proj, after, self.post_eps, not self.draft, t, db, self.sync, me
                )
                layer_norm.normalize(x, norm, ffn, self.eps, not self.draft, t, db, self.sync, me)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("mlp.gate_up"):
            w = self.project(w, me, norm, act, gate_up=True)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("mlp.down"):
            w = self.project(w, me, act, proj)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.out"):
            if t < tokens:
                layer_norm.residual(
                    x, proj, final, self.post_eps, not self.draft, t, db, self.sync, me
                )
                if p.tap >= 0:
                    self.sync.sync()
                    for j in cutlass.range_constexpr(self.h // COMPUTE_THREADS):
                        col = j * COMPUTE_THREADS + tid
                        p.taps[t, p.tap, col] = x[t, col]
        return w

    @cute.kernel
    def kernel(
        self,
        atoms,
        sources,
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
    ):
        self.begin_roles(
            layouts={"WS": box_layout(self.w.n), "DB": cute.make_layout(self.db_floats)}
        )
        parts = [
            tma_partition(atom, self.buffer("WS"), src, (ROWS, BOX))
            for atom, src in zip(atoms, sources)
        ]
        stage = parts[0][0]
        dest = StageView(stage, axis=cute.rank(stage) - 1)
        self.run_roles(
            LayerParams(
                atoms,
                tuple(p[1] for p in parts),
                dest,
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
        parts = [swizzled_atom(w) for w in weights]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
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
        ).launch(**self.launch_config(grid=(ctas, 1, 1)), cooperative=True, stream=stream)


def b200_block(config, tokens: int, device: torch.device | str) -> bool:
    """Dispatch only the measured 30B and assistant shapes, not smaller local checkpoints."""
    draft = isinstance(config, MuseGlimmerAssistantConfig)
    if not (
        tokens == 16
        and config.head_dim == 128
        and config.hidden_size == 6656
        and config.intermediate_size == 19968
        and config.num_attention_heads == 32
        and config.num_key_value_heads == (8 if draft else 2)
    ):
        return False
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor, props.multi_processor_count) == (10, 0, 148)


@jit_cache
def compile_layer(op: WarpSpecialized, gpu_arch: str):
    tokens = op.fixed_tokens or cute.sym_int()
    capacity = cute.sym_int()

    def bf(*shape):
        return make_fake_compact_tensor(BFloat16, shape)

    norm = 128 if op.draft else op.h
    weights = tuple(bf(*shape) for shape in op.shapes)
    if op.lookahead:
        weights = weights, weights[: op.lookahead], Int32(1)
    compile_fn = compile_with_prefetch if isinstance(op, TargetKernel) else compile_tvm_ffi
    return compile_fn(
        op,
        weights,
        tuple(bf(n) for n in (op.h, op.h, norm, norm)),
        bf(tokens, op.h),
        tuple(
            make_fake_compact_tensor(BFloat16, (tokens, width), assumed_align=op.scratch_align)
            for width in op.widths
        ),
        bf(capacity, op.nkv * 128),
        bf(capacity, op.nkv * 128),
        make_fake_compact_tensor(Int64, (1,), assumed_align=8),
        make_fake_compact_tensor(Float32, (64,)),
        make_fake_compact_tensor(Int32, (op.state_words,)),
        Int32(1),
        Int32(1),
        bf(tokens, cute.sym_int(), op.h),
        Int32(1),
        Int32(1),
        gpu_arch=gpu_arch,
    )


class Layers:
    """Single-stream residual stack with shared scratch. Each call mutates its embedding input.

    B200 packed target weights serve only the fixed 16-row verifier. Load
    row-major weights for a different width or to share them across widths.
    Warm the packed target eagerly before capture: the first launch selects
    the resident grid, which must not change once graphs share its counters.
    """

    def __init__(
        self,
        config: MuseGlimmerTextConfig | MuseGlimmerAssistantConfig,
        layers,
        cache: ref.Cache,
        tokens: int,
        taps: tuple[int, ...] = (),
    ):
        draft = isinstance(config, MuseGlimmerAssistantConfig)
        h, m = config.hidden_size, config.intermediate_size
        nq, nkv = config.num_attention_heads, config.num_key_value_heads
        if not 1 <= tokens <= 16 or tokens > cache.max_len:
            raise ValueError("Glimmer layers require a block of 1..16 rows within cache capacity")
        if min(nq, nkv) <= 0 or config.head_dim != 128 or nq % nkv or nq * 128 % TILE_K:
            raise ValueError(
                "Glimmer layers require 128-wide GQA heads and a tiled output projection"
            )
        if (
            min(h, m) <= 0
            or h % TILE_K
            or m % TILE_K
            or max(h * m, h * nq * 128, cache.max_len * nkv * 128) >= 2**31
        ):
            raise ValueError("Glimmer layers require 256-wide tiles and int32 matrix offsets")
        if len(set(taps)) != len(taps) or any(not 0 <= i < len(layers) for i in taps):
            raise ValueError("Glimmer feature taps must be distinct layer indices")
        device = cache.k.device
        self.gpu_arch = device_gpu_arch(device)
        self.ctas = torch.cuda.get_device_properties(device).multi_processor_count
        split_kv = self.gpu_arch == "sm_100a" and not draft
        if self.ctas < tokens:
            raise ValueError("Glimmer requires at least one resident CTA per token")
        specialized = b200_block(config, tokens, device)
        if specialized and draft and not taps:
            from .draft_sm100 import DraftKernel

            self.op = DraftKernel.get_or_build(config.rms_norm_eps, alias_check="strict")
        elif specialized and not draft and layers and layers[0].q.ndim == 4:
            self.op = TargetKernel.get_or_build(
                config.rms_norm_eps,
                config.post_norm_eps,
                config.qk_scale_factor,
                alias_check="strict",
            )
        else:
            # Two 32-row Q/K/V/gate tiles per CTA on the large row-major target.
            if split_kv and self.ctas == 148 and (nq, nkv) == (32, 2):
                self.ctas = 136
            # GB10 has less shared memory per CTA for in-flight weight tiles.
            stages, k_unroll = (6, 4) if self.gpu_arch == "sm_100a" else (2, 1)
            self.op = LayerKernel.get_or_build(
                h,
                m,
                nq,
                nkv,
                (tokens + MMA_N - 1) // MMA_N,
                draft,
                config.rms_norm_eps,
                config.rms_norm_eps if draft else config.post_norm_eps,
                1.0 if draft else config.qk_scale_factor,
                stages,
                k_unroll,
                split_kv,
                alias_check="strict",
            )
        if self.op.fixed_tokens is not None:
            self.ctas = self.op.ctas
        self._admitting = isinstance(self.op, TargetKernel)
        self.state = torch.zeros(self.op.state_words, device=device, dtype=torch.int32)
        self.freq = ref.inverse_frequency(config, device)
        self.scratch = tuple(
            torch.empty((tokens, n), device=device, dtype=torch.bfloat16) for n in self.op.widths
        )
        if any(t.data_ptr() % self.op.scratch_align for t in self.scratch):
            raise ValueError("unaligned Glimmer layer scratch")
        self.tokens, self.h, self.ntaps = tokens, h, len(taps)
        self.layers = []
        for i, layer in enumerate(layers):
            if draft:
                a = layer.self_attn
                f = layer.mlp
                matrices = (
                    a.q_proj.weight,
                    a.k_proj.weight,
                    a.v_proj.weight,
                    a.o_proj.weight,
                    f.gate_proj.weight,
                    f.up_proj.weight,
                    f.down_proj.weight,
                )
                norms = (
                    layer.input_layernorm.weight,
                    layer.post_attention_layernorm.weight,
                    a.q_norm.weight,
                    a.k_norm.weight,
                )
                rope = True
            else:
                matrices = (
                    layer.q,
                    layer.k,
                    layer.v,
                    layer.gate,
                    layer.o,
                    layer.gate_proj,
                    layer.up_proj,
                    layer.down_proj,
                )
                norms = (
                    layer.input_norm,
                    layer.pre_ffn_norm,
                    layer.post_attn_norm,
                    layer.post_ffn_norm,
                )
                rope = bool(config.layer_rope_theta[i])
            local = config.layer_types[i] == "sliding_attention"
            window = config.sliding_window if local else cache.max_len
            if not window or window < 1:
                raise ValueError("Glimmer attention needs a positive window")
            tap = taps.index(i) if i in taps else -1
            keys, values = cache.k[i].flatten(1), cache.v[i].flatten(1)
            for tensor, shape in zip(matrices, self.op.shapes, strict=True):
                if (
                    tensor.shape != shape
                    or tensor.device != device
                    or tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError(
                        f"expected aligned contiguous BF16 projection {shape} on {device}"
                    )
            self.layers.append((matrices, norms, keys, values, window, int(rope), tap))

    def kernels(self):
        return [(compile_layer, self.op, self.gpu_arch)]

    def __call__(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self._admitting:
            with torch.cuda.device(x.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Warm the packed Glimmer target eagerly before graph capture"
                    )
        features = x.new_empty((self.tokens, max(self.ntaps, 1), self.h))
        launch = compile_layer(self.op, self.gpu_arch)
        for i, (matrices, norms, keys, values, window, rope, tap) in enumerate(self.layers):
            weights = matrices
            if self.op.lookahead:
                # Prefetch the next layer's Q/K/V (plus gate for the target).
                # The last layer needs valid but unused descriptors.
                more = i + 1 < len(self.layers)
                lookahead = self.layers[i + 1][0] if more else matrices
                weights = matrices, lookahead[: self.op.lookahead], int(more)
            args = (
                weights,
                norms,
                x,
                self.scratch,
                keys,
                values,
                pos,
                self.freq,
                self.state,
                window,
                rope,
                features,
                tap,
            )
            try:
                launch(*args, self.ctas)
            except CUDADialectError as error:
                # A cooperative grid can be rejected even on a 148-SM device.
                # Only retry a rejected first launch, before any in-place updates.
                if (
                    error.error_code != cuda.CUresult.CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE
                    or not self._admitting
                ):
                    raise
                compact = self.op.compact()
                launch = compile_layer(compact, self.gpu_arch)
                launch(*args, compact.ctas)
                self.op, self.ctas = compact, compact.ctas
            if self._admitting:
                self._admitting = False
        return features[:, : self.ntaps]
