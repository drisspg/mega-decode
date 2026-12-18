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

from mega_decode.glimmer import layer_attention, layer_norm, layer_quant, ref
from mega_decode.glimmer.layer_params import PortableParams
from mega_decode.glimmer.layer_sync import grid_sync
from mega_decode.glimmer.target_sm100 import SPLIT_MIN_KEYS, TargetKernel
from mega_decode.glimmer.target_sm100_quant import W4OnlyTarget, W4Target
from mega_decode.megakernel.code_prefetch import compile_with_prefetch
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
from mega_decode.megakernel.device import hardware, refuse_capture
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
        packing: tuple[int, ...] = (),
        independent: bool = False,
    ):
        self.independent = independent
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
        # Logical weights per BF16-sized word in the common TMA ring.
        self.factors = packing or (1,) * len(self.shapes)
        self.mixed = bool(packing)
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
        if self.independent:
            kind += "_batch"
        if self.mixed:
            kind += "_mixed_" + "".join(map(str, self.factors))
        return f"glimmer_layer_{kind}_h{self.h}_m{self.m}_g{self.groups}_s{self.w.n}"

    @cute.jit
    def first_tile(self, offset: cutlass.Constexpr):
        tile = cute.arch.block_idx()[0]
        if cutlass.const_expr(offset != 0):
            tile = (tile + offset) % cute.arch.grid_dim()[0]
        return tile

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: PortableParams, *, w: Producer):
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
                        for k in cutlass.range(
                            cute.ceil_div(cols // TILE_K, self.factors[i]), unroll=1
                        ):
                            for j in cutlass.range_constexpr(count):
                                w = load_boxes(w, p.atoms[i + j], p.tiles[i + j], tile, k, 1, "WS")
        return w

    @cute.jit
    def project(self, w, me, p, x, out, index: cutlass.Constexpr):
        factor = self.factors[index]
        gate_up = index == len(self.shapes) - 3
        if cutlass.const_expr(factor == 2 and (index == 0 or index >= len(self.outputs))):
            layer_quant.round_input(x, p.scales[index][0], me)
            grid_sync(p.state, self.sync, me.tid)
        for tile in cutlass.range(
            self.first_tile(self.offsets[index]),
            out.shape[1] // ROWS,
            cute.arch.grid_dim()[0],
            unroll=1,
        ):
            with self.trace_region("tile"):
                if cutlass.const_expr(factor == 1):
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
                else:
                    params = p.scales[index : index + (2 if gate_up else 1)]
                    w = layer_quant.quant_tile(
                        w,
                        x,
                        out,
                        tile,
                        self.groups,
                        params,
                        factor,
                        self.buffer("DB"),
                        self.sync,
                        me,
                    )
        return w

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: PortableParams, *, w: Consumer, me: Local):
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
        # Row-local phases can span more rows than the resident grid. A CTA
        # finishes each row before reusing its reduction scratch for the next.
        first, stride = cute.arch.block_idx()[0], cute.arch.grid_dim()[0]
        with self.trace_region("input.norm"):
            for t in cutlass.range(first, tokens, stride, unroll=1):
                layer_norm.normalize(
                    x, norm, before, self.eps, not self.draft, t, db, self.sync, me
                )
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("qkv.gate"):
            for i in cutlass.range_constexpr(len(self.outputs)):
                w = self.project(w, me, p, norm, p.scratch[2 + i], i)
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
            w = self.project(w, me, p, attn, proj, len(self.outputs))
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.norm"):
            for t in cutlass.range(first, tokens, stride, unroll=1):
                layer_norm.residual(
                    x, proj, after, self.post_eps, not self.draft, t, db, self.sync, me
                )
                layer_norm.normalize(x, norm, ffn, self.eps, not self.draft, t, db, self.sync, me)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("mlp.gate_up"):
            w = self.project(w, me, p, norm, act, len(self.outputs) + 1)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("mlp.down"):
            w = self.project(w, me, p, act, proj, len(self.outputs) + 3)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.out"):
            for t in cutlass.range(first, tokens, stride, unroll=1):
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
        scales,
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
            PortableParams(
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
                scales,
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
        if cutlass.const_expr(self.mixed):
            matrices, scales = weights
        else:
            matrices, scales = weights, ()
        parts = [swizzled_atom(w) for w in matrices]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
            scales,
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
    """Dispatch only the measured 30B and assistant shapes, not smaller local checkpoints,
    on a GPU that holds the B200 kernels' grids."""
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
    return hardware(device).b200_class


def _mixed_target(
    config: MuseGlimmerTextConfig, packing: tuple[int, ...], full: bool = False
) -> TargetKernel:
    # Warpdrive roles bind a fixed set of ring endpoints at compile time.
    if 4 not in packing:
        cls = TargetKernel
    elif all(f == 4 for f in packing):
        cls = W4OnlyTarget
    else:
        cls = W4Target
    return cls.get_or_build(
        config.rms_norm_eps,
        config.post_norm_eps,
        config.qk_scale_factor,
        packing=packing,
        full=full,
        **STRICT_CHECKS,
    )


def _lookahead(i: int, op: WarpSpecialized, layers: list, mixed_ops: tuple) -> tuple:
    """Bind the next Q/K/V (and target gate) only when descriptor layouts match."""
    weights = layers[i][0]
    n = op.lookahead
    if not n:
        return weights
    more = i + 1 < len(layers)
    if more and mixed_ops:
        nxt = mixed_ops[i + 1]
        more = op.mixed == nxt.mixed and op.factors[:n] == nxt.factors[:n]
    # TMA still needs valid descriptors at a format change or stack end.
    lookahead = layers[i + 1][0] if more else weights
    if isinstance(op, TargetKernel) and op.mixed:
        lookahead = lookahead[0]
    return weights, lookahead[:n], int(more)


@jit_cache
def compile_layer(op: WarpSpecialized, gpu_arch: str):
    tokens = op.fixed_tokens or cute.sym_int()
    capacity = cute.sym_int()
    if isinstance(op, LayerKernel) and op.independent:
        sequences = cute.sym_int()
        kv = (sequences, capacity, op.nkv * 128)
        pos = make_fake_compact_tensor(Int32, (sequences,), assumed_align=4)
    else:
        kv = (capacity, op.nkv * 128)
        pos = make_fake_compact_tensor(Int64, (1,), assumed_align=8)

    def bf(*shape):
        return make_fake_compact_tensor(BFloat16, shape)

    norm = 128 if op.draft else op.h
    mixed = isinstance(op, (LayerKernel, TargetKernel)) and op.mixed
    if mixed:
        weights = layer_quant.signature(op.shapes, op.factors)
    else:
        weights = tuple(bf(*shape) for shape in op.shapes)
    if op.lookahead:
        matrices = weights[0] if mixed else weights
        weights = weights, matrices[: op.lookahead], Int32(1)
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
        bf(*kv),
        bf(*kv),
        pos,
        make_fake_compact_tensor(Float32, (64,)),
        make_fake_compact_tensor(Int32, (op.state_words,)),
        Int32(1),
        Int32(1),
        bf(tokens, cute.sym_int(), op.h),
        Int32(1),
        Int32(1),
        gpu_arch=gpu_arch,
    )


def row_capacity(sms: int) -> int:
    """Bound the unrolled MMA groups to the tested schedules: eight on Spark,
    or one row per SM on larger devices."""
    return max(8 * MMA_N, sms)


class LayerCapacityError(ValueError):
    """The cache or projection schedule cannot fit all rows in one layer launch."""


class Layers:
    """Single-stream residual stack with shared scratch. Each call mutates its embedding input.

    A sequence axis in the cache selects independent blocks. The rows of each
    block are consecutive, starting at its sequence's int32 position. Otherwise
    an int64 scalar starts one block.

    B200 uses a 16-row target schedule for packed BF16 and for ModelOpt
    stacks with at least one quantized projection in each layer. Warm it
    eagerly before capture: the first pass selects the resident grid for
    all recipes sharing the counters. Other widths need row-major weights.

    A fully quantized B200 target whose cache holds a block starting at
    ``SPLIT_MIN_KEYS`` also builds ``split_ops``: full-attention layers on the
    variant that splits keys over many CTAs. Setting ``split`` launches them
    (graphs keep the setting they captured). Both stacks are correct at any
    position; the split code slows a layer even when untaken, so callers set
    ``split`` from ``split_from``, the block start where it pays off.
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
        independent = cache.k.ndim == 5
        sequences = cache.k.shape[1] if independent else 1
        if sequences < 1 or tokens % sequences:
            raise ValueError("Glimmer batches require equally sized blocks per cache slot")
        steps = tokens // sequences
        if not 1 <= steps <= 16 or steps > cache.max_len:
            raise ValueError("Glimmer layers require a block of 1..16 rows within cache capacity")
        if independent and draft and steps != config.block_size:
            raise ValueError("Glimmer draft batches require the full noise block per slot")
        if min(nq, nkv) <= 0 or config.head_dim != 128 or nq % nkv or nq * 128 % TILE_K:
            raise ValueError(
                "Glimmer layers require 128-wide GQA heads and a tiled output projection"
            )
        if min(h, m) <= 0 or h % TILE_K or m % TILE_K or max(h * m, h * nq * 128) >= 2**31:
            raise ValueError("Glimmer layers require 256-wide tiles and int32 matrix offsets")
        if cache.k.shape[1:].numel() >= 2**31:
            raise LayerCapacityError("Glimmer requires int32 offsets within each layer's KV")
        if len(set(taps)) != len(taps) or any(not 0 <= i < len(layers) for i in taps):
            raise ValueError("Glimmer feature taps must be distinct layer indices")
        device = cache.k.device
        hw = hardware(device)
        self.gpu_arch = hw.gpu_arch
        self.ctas = hw.sms
        split_kv = hw.tcgen05 and not draft
        limit = row_capacity(hw.sms)
        if tokens > limit:
            raise LayerCapacityError(f"Glimmer layers support up to {limit} rows on this device")
        specialized = not independent and b200_block(config, tokens, device)
        if specialized and draft and not taps:
            from .draft_sm100 import DraftKernel

            self.op = DraftKernel.get_or_build(config.rms_norm_eps, **STRICT_CHECKS)
        elif (
            specialized
            and not draft
            and layers
            and isinstance(layers[0].q, torch.Tensor)
            and layers[0].q.ndim == 4
        ):
            self.op = TargetKernel.get_or_build(
                config.rms_norm_eps,
                config.post_norm_eps,
                config.qk_scale_factor,
                **STRICT_CHECKS,
            )
        else:
            # Two 32-row Q/K/V/gate tiles per CTA on the large row-major target.
            if split_kv and hw.b200_class and (nq, nkv) == (32, 2) and tokens <= 136:
                self.ctas = 136
            # GB10 has less shared memory per CTA for in-flight weight tiles.
            stages, k_unroll = (6, 4) if hw.tcgen05 else (2, 1)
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
                independent=independent,
                **STRICT_CHECKS,
            )
        self.freq = ref.inverse_frequency(config, device)
        self.tokens, self.h, self.ntaps = tokens, h, len(taps)
        self.layers = []
        recipes = {}
        full = set()  # full-attention layer indices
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
            keys, values = cache.k[i].flatten(-2), cache.v[i].flatten(-2)
            packing, matrices = layer_quant.bind(matrices, self.op.shapes, device)
            if packing:
                recipes[i] = packing
            if not local:
                full.add(i)
            self.layers.append((matrices, norms, keys, values, window, int(rope), tap))

        # A stack shares counters: row-major BF16 layers need the portable
        # protocol, so select the fixed grid only for a fully mixed stack.
        self.mixed_ops = self.split_ops = ()
        self.split = False
        if recipes:
            formats = set(recipes.values())
            fixed = specialized and not draft and len(recipes) == len(layers)
            if fixed:
                variants = {fmt: _mixed_target(config, fmt) for fmt in formats}
                self.op = variants[recipes[0]]
            else:
                variants = {fmt: self.op.with_settings(packing=fmt) for fmt in formats}
            self.mixed_ops = tuple(
                variants[recipes[i]] if i in recipes else self.op for i in range(len(layers))
            )
            if fixed and full and cache.max_len - tokens >= SPLIT_MIN_KEYS:
                split = {recipes[i]: _mixed_target(config, recipes[i], full=True) for i in full}
                self.split_ops = tuple(
                    split[recipes[i]] if i in full else op for i, op in enumerate(self.mixed_ops)
                )
        if self.op.fixed_tokens is not None:
            self.ctas = self.op.ctas
        # Size the scratch for the final kernels: a mixed stack replaces the portable one,
        # and each kernel takes a prefix of the widest kernel's scratch.
        widths = max((op.widths for op in self.mixed_ops + self.split_ops or (self.op,)), key=len)
        self.scratch = tuple(
            torch.empty((tokens, n), device=device, dtype=torch.bfloat16) for n in widths
        )
        if any(t.data_ptr() % self.op.scratch_align for t in self.scratch):
            raise ValueError("unaligned Glimmer layer scratch")
        self._admitting = isinstance(self.op, TargetKernel)
        self.state = torch.zeros(self.op.state_words, device=device, dtype=torch.int32)

    @property
    def split_from(self) -> int | None:
        """The block start from which ``split`` pays off; None without ``split_ops``."""
        return SPLIT_MIN_KEYS if self.split_ops else None

    def kernels(self):
        ops = dict.fromkeys(self.mixed_ops + self.split_ops or (self.op,))
        return [(compile_layer, op, self.gpu_arch) for op in ops]

    def __call__(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self._admitting:
            refuse_capture(x.device, "Warm the Glimmer target eagerly before graph capture")
        features = x.new_empty((self.tokens, max(self.ntaps, 1), self.h))
        if self.mixed_ops:
            launches = {op: fn(op, arch) for fn, op, arch in self.kernels()}
        else:
            launch = compile_layer(self.op, self.gpu_arch)
        for i, (_, norms, keys, values, window, rope, tap) in enumerate(self.layers):
            ops = (self.split and self.split_ops) or self.mixed_ops
            op = ops[i] if ops else self.op
            if ops:
                launch = launches[op]
            args = (
                _lookahead(i, op, self.layers, ops),
                norms,
                x,
                self.scratch[: len(op.widths)],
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
                # Retry only the rejected layer during the first eager pass.
                # Both grids advance each retained cohort by eight per edge;
                # completed layers need neither a counter reset nor a replay.
                if (
                    error.error_code != cuda.CUresult.CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE
                    or not self._admitting
                ):
                    raise
                compact = op.compact()
                launch = compile_layer(compact, self.gpu_arch)
                launch(*args, compact.ctas)
                self.ctas = compact.ctas
                if self.mixed_ops:
                    self.mixed_ops = tuple(op.compact() for op in self.mixed_ops)
                    self.split_ops = tuple(op.compact() for op in self.split_ops)
                    launches = {op: fn(op, arch) for fn, op, arch in self.kernels()}
                self.op = self.mixed_ops[0] if self.mixed_ops else compact
                self._admitting = False
        self._admitting = False
        return features[:, : self.ntaps]
