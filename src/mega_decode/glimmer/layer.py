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
    RoleConfig,
    SmemPlan,
    StageView,
    Tma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, cute

# Register CUDA launch errors with TVM-FFI even on a fresh-process disk cache hit.
from cutlass.cutlass_dsl.tvm_ffi_provider import CUDADialectError
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import (
    draft_conv,
    draft_packing,
    layer_attention,
    layer_norm,
    layer_quant,
    ref,
)
from mega_decode.glimmer.dflash_config import DFlash2Config
from mega_decode.glimmer.layer_params import PortableParams
from mega_decode.glimmer.target_sm100 import META_RECIPE, SPLIT_MIN_KEYS, TargetKernel
from mega_decode.glimmer.target_sm100_quant import BatchW4Target, W4OnlyTarget, W4Target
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
from mega_decode.megakernel.device import Hardware, hardware, refuse_capture
from mega_decode.megakernel.formats import BF16, KV_BLOCK, NVFP4
from mega_decode.megakernel.grid_sync import grid_sync
from mega_decode.megakernel.kv_cache import KVStore, planes
from mega_decode.megakernel.multi_gemv import dense_tile
from mega_decode.megakernel.ring import (
    box_layout,
    load_boxes,
    tma_partition,
)


class LayerKernel(WarpSpecialized):
    fixed_tokens = None
    split_min_keys = 8192  # Not timed below this on GB10, the only GPU that splits here.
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
        kv: str = BF16,
        packed_draft: bool = False,
        split_ctas: int = 0,
        tree: bool = False,
    ):
        """``split_ctas`` is the launch grid of a solo target that splits its keys: one CTA
        per (KV head, UNIT_TOKENS query rows, key range). 0 keeps each task on one CTA."""
        self.tree = tree
        self.independent = independent
        self.kv = kv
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
        self.factors = packing or (1,) * len(self.shapes)
        self.stream_draft = (
            draft and not independent and stages == 2 and packing == (4,) * 7 and self.kv == BF16
        )
        self.packed_draft = packed_draft
        if packed_draft:
            assert self.stream_draft and groups == 2 and not (h % 512 or q % 512 or m % 512)
        # Multi-group target splits are SM100 only. Let the loader donate
        # registers for the paired W4A4 accumulators: with only the last group clamped this
        # removed spills at 64 rows (GB300, 30B, 64 keys: 472 -> 427 us per layer).
        if not draft and split_kv and groups >= 4 and self.factors[-3] == 5:
            self.roles = {
                "load": RoleConfig(COMPUTE_WARPS, regs=56),
                "compute": RoleConfig(range(COMPUTE_WARPS), regs=224),
            }
        # Keep the paired Gate/Up and scale indices unchanged. Only the TMA
        # descriptors include the two BF16 delta projections, at indices 7/8.
        self.projections = self.shapes + (((draft_conv.width(h), h),) * 2 if draft else ())
        self.formats = self.factors + ((1, 1) if draft else ())
        self.order = draft_conv.ORDER if draft else (0, 1, 2, 3, 4, 5, 7)
        # Deal Q, K, V and gate as one round-robin sequence. Each offset is the
        # distance from that matrix's first tile to the end of the sequence.
        self.offsets = tuple(sum(self.outputs[i:]) // ROWS for i in range(len(self.projections)))
        self.mixed = bool(packing)
        self.k_unroll = k_unroll
        self.split_kv = split_kv
        self.db_floats = layer_attention.SPLIT_FLOATS if split_kv else DBUF_FLOATS
        self.widths = (h, h, *self.outputs, q, m)
        self.split_ctas = split_ctas
        if split_ctas:
            self.rows = groups * MMA_N
            self.split_parts = self.rows // layer_attention.UNIT_TOKENS
            self.split_units = nkv * self.split_parts
            self.splits = split_ctas // self.split_units
            assert not (draft or independent) and nq == nkv * layer_attention.GROUP
            assert self.splits * self.split_units == split_ctas
            assert 0 < self.splits <= layer_attention.MAX_SPLITS
            self.db_floats = layer_attention.KV_STAGE_FLOATS
            # One FP32 partial per CTA, backed by the stack's BF16 scratch.
            self.widths += (2 * split_ctas * layer_attention.PARTIAL_FLOATS // self.rows,)
        if draft:
            self.widths += (draft_conv.width(h),)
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
        if self.split_kv and not self.draft and self.w.n == 2:
            kind += "_warp_split"
        if self.split_ctas:
            kind += "_spark_split"
        if self.tree:
            kind += "_tree"
        if self.packed_draft:
            kind += "_packed"
        if self.kv != BF16:
            kind += f"_kv{self.kv}"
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
        for i in self.order:
            # The two SwiGLU matrices share an input fragment and alternate in the ring.
            count = 2 if i == len(self.shapes) - 3 else 1
            rows, cols = self.projections[i]
            for tile in cutlass.range(
                self.first_tile(self.offsets[i]),
                rows // ROWS,
                cute.arch.grid_dim()[0],
                unroll=1,
            ):
                with self.trace_region("tile"):
                    for k in cutlass.range(
                        cute.ceil_div(cols // TILE_K, layer_quant.weight_packing(self.formats[i])),
                        unroll=1,
                    ):
                        for j in cutlass.range_constexpr(count):
                            if cutlass.const_expr(
                                self.stream_draft
                                and not self.packed_draft
                                and self.formats[i] == 4
                            ):
                                # One lane per row hints the middle of this stage's 64 scale
                                # bytes while the previous stage is still in flight.
                                scales = p.scales[i + j][0]
                                row = tile * ROWS + cute.arch.lane_idx()
                                col = cutlass.min(k * 64 + 32, scales.shape[1] - 1)
                                cute.arch.prefetch(
                                    (scales[row, None].iterator + col).llvm_ptr, cache_level="L2"
                                )
                            if cutlass.const_expr(self.packed_draft and self.formats[i] == 1):
                                w = draft_packing.load_delta(
                                    w, p.atoms[i], p.tiles[i], tile, k, rows // ROWS
                                )
                            else:
                                w = load_boxes(w, p.atoms[i + j], p.tiles[i + j], tile, k, 1, "WS")
        return w

    @cute.jit
    def project(self, w, me, p, x, out, index: cutlass.Constexpr):
        factor = self.formats[index]
        gate_up = index == len(self.shapes) - 3
        # bind() guarantees one input scale for Q/K/V[/gate] and for Gate/Up.
        # Round and publish that scratch once, not once per 32-column output tile.
        if cutlass.const_expr(factor in (2, 5) and (index == 0 or index >= len(self.outputs))):
            if cutlass.const_expr(factor == 5):
                layer_quant.round_nvfp4_input(x, p.scales[index][2], me)
            else:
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
                        decode=draft_packing.delta_words
                        if cutlass.const_expr(self.packed_draft)
                        else None,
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
                        prefetch_scales=self.w.n == 2 and self.groups == 2,
                    )
        return w

    @cute.jit
    def prepare_conv(self, w, me, p, index: cutlass.Constexpr):
        norm, proj = p.scratch[:2]
        delta = p.scratch[7]
        base = p.norms[4 + index - draft_conv.ATTENTION]
        with self.trace_region("conv.project"):
            w = self.project(w, me, p, norm, delta, index)
        grid_sync(p.state, self.sync, me.tid)
        with self.trace_region("conv.prepare"):
            for t in cutlass.range(
                cute.arch.block_idx()[0], p.x.shape[0], cute.arch.grid_dim()[0], unroll=1
            ):
                draft_conv.apply(norm, proj, base, delta, t, me, False, self.stream_draft)
        grid_sync(p.state, self.sync, me.tid)
        return w

    @cute.jit
    def attend_split(self, me, p, q, gate, out, scratch, db):
        parts, units, splits = self.split_parts, self.split_units, self.splits
        layout = cute.make_layout(
            (
                layer_attention.PARTIAL_ROW,
                layer_attention.GROUP,
                layer_attention.UNIT_TOKENS,
                splits,
                units,
            )
        )
        partials = cute.make_tensor(cute.recast_ptr(scratch.iterator, dtype=Float32), layout)
        cta = cute.arch.block_idx()[0]
        unit, split = cta % units, cta // units
        kv, part = unit // parts, unit % parts
        if cutlass.const_expr(self.tree):
            pos, paths = p.pos
            start = Int32(pos[0])
            first, end = layer_attention.tree_split_keys(start, p.window, split, Int32(splits))
        else:
            paths = None
            start = Int32(p.pos[0])
            first, end = layer_attention.split_keys(start, part, p.window, split, Int32(splits))
        layer_attention.attend_split(
            me,
            q,
            p.keys,
            p.values,
            start,
            p.window,
            kv,
            part,
            first,
            end,
            db,
            partials[None, None, None, split, unit],
            self.sync.sync,
            causal_v=not self.tree,
            paths=paths,
        )
        grid_sync(p.state, self.sync, me.tid)
        # On GB10, 512 rows on 384 warps: the first 128 warps own a second row.
        for row in cutlass.range(
            cta * COMPUTE_WARPS + me.warp,
            self.rows * self.nq,
            self.split_ctas * COMPUTE_WARPS,
            unroll=1,
        ):
            token, head = row // self.nq, row % self.nq
            owner = head // layer_attention.GROUP * parts + token // layer_attention.UNIT_TOKENS
            layer_attention.merge_splits(
                me.lane,
                partials[None, None, None, None, owner],
                Int32(splits),
                token,
                head,
                gate[token, None],
                out[token, None],
                None,
            )

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: PortableParams, *, w: Consumer, me: Local):
        x = p.x
        tokens = x.shape[0]
        db = self.buffer("DB")
        norm, proj, q, k, v = p.scratch[:5]
        if cutlass.const_expr(self.draft):
            attn, act, delta = p.scratch[5:]
            before, ffn, q_norm, k_norm, after, final = p.norms
            gate = None
            prepared = proj
        else:
            gate, attn, act = p.scratch[5:8]
            before, ffn, after, final = p.norms
            q_norm, k_norm, delta = None, None, None
            prepared = norm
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
        if cutlass.const_expr(self.draft):
            w = self.prepare_conv(w, me, p, draft_conv.ATTENTION)
        with self.trace_region("qkv.gate"):
            for i in cutlass.range_constexpr(len(self.outputs)):
                w = self.project(w, me, p, prepared, p.scratch[2 + i], i)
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
            if cutlass.const_expr(self.split_ctas):
                self.attend_split(me, p, q, gate, attn, p.scratch[8], db)
            else:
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
                    head_major=self.stream_draft,
                )
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("out.proj"):
            w = self.project(w, me, p, attn, proj, len(self.outputs))
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.norm"):
            for t in cutlass.range(first, tokens, stride, unroll=1):
                if cutlass.const_expr(self.draft):
                    draft_conv.apply(proj, x, after, delta, t, me, True, self.stream_draft)
                    if cutlass.const_expr(self.stream_draft):
                        # Vector stores and the scalar FFN norm own different columns.
                        self.sync.sync()
                else:
                    layer_norm.residual(x, proj, after, self.post_eps, True, t, db, self.sync, me)
                layer_norm.normalize(x, norm, ffn, self.eps, not self.draft, t, db, self.sync, me)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        if cutlass.const_expr(self.draft):
            w = self.prepare_conv(w, me, p, draft_conv.MLP)
        with self.trace_region("mlp.gate_up"):
            w = self.project(w, me, p, prepared, act, len(self.outputs) + 1)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("mlp.down"):
            w = self.project(w, me, p, act, proj, len(self.outputs) + 3)
        with self.trace_region("grid.sync"):
            grid_sync(p.state, self.sync, tid)
        with self.trace_region("residual.out"):
            for t in cutlass.range(first, tokens, stride, unroll=1):
                if cutlass.const_expr(self.draft):
                    draft_conv.apply(proj, x, final, delta, t, me, True, self.stream_draft)
                else:
                    layer_norm.residual(x, proj, final, self.post_eps, True, t, db, self.sync, me)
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
        if cutlass.const_expr(self.draft):
            bound, convs = weights
        else:
            bound, convs = weights, ()
        if cutlass.const_expr(self.mixed):
            matrices, scales = bound
        else:
            matrices, scales = bound, ()
        parts = [layer_quant.projection_atom(w) for w in matrices + convs]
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


def b200_block(config, tokens: int, device: torch.device | str, *, sequences: int = 1) -> bool:
    """Dispatch only the measured 30B and assistant shapes, not smaller local checkpoints,
    on a GPU that holds the B200 kernels' grids."""
    draft = isinstance(config, DFlash2Config)
    if not (
        1 <= sequences <= 4
        and tokens == 16
        and config.head_dim == 128
        and config.hidden_size == 6656
        and config.intermediate_size == 19968
        and config.num_attention_heads == 32
        and config.num_key_value_heads == (8 if draft else 2)
    ):
        return False
    return hardware(device).b200_class


def _geometry(
    config: MuseGlimmerTextConfig | DFlash2Config, cache: ref.Cache, tokens: int
) -> tuple[bool, int, int]:
    """Whether ``cache`` holds independent sequences, how many, and the rows each gets of a
    ``tokens``-row launch. Raises ValueError for a model, cache or block the layer kernels
    cannot take, and its LayerCapacityError for one that only exceeds a launch."""
    draft = isinstance(config, DFlash2Config)
    h, m = config.hidden_size, config.intermediate_size
    nq, nkv = config.num_attention_heads, config.num_key_value_heads
    tensors = [t for group in cache.groups for t in (*planes(group.k), *planes(group.v))]
    independent = tensors[0].ndim == 5
    sequences = tensors[0].shape[1] if independent else 1
    if sequences < 1 or tokens % sequences:
        raise ValueError("Glimmer batches require equally sized blocks per cache slot")
    steps = tokens // sequences
    if not 1 <= steps <= 16 or steps > cache.max_len:
        raise ValueError("Glimmer layers require a block of 1..16 rows within cache capacity")
    if draft:
        config.validate()
        if steps != config.block_size:
            raise ValueError("Glimmer draft batches require the full noise block per slot")
        if config.block_size != draft_conv.BLOCK or config.conv_group_size != draft_conv.GROUP:
            raise ValueError("Glimmer DFlash-2 requires 16-row blocks and groups of 16")
    if min(nq, nkv) <= 0 or config.head_dim != 128 or nq % nkv or nq * 128 % TILE_K:
        raise ValueError("Glimmer layers require 128-wide GQA heads and a tiled output projection")
    if min(h, m) <= 0 or h % TILE_K or m % TILE_K or max(h * m, h * nq * 128) >= 2**31:
        raise ValueError("Glimmer layers require 256-wide tiles and int32 matrix offsets")
    if any(t.shape[1:].numel() >= 2**31 for t in tensors):
        raise LayerCapacityError("Glimmer requires int32 offsets within each layer's KV")
    limit = row_capacity(hardware(tensors[0].device).sms)
    if tokens > limit:
        raise LayerCapacityError(f"Glimmer layers support up to {limit} rows on this device")
    return independent, sequences, steps


def draft_fast_path(config: DFlash2Config, cache: ref.Cache) -> bool:
    """Whether ``DraftLayers`` denoises this assistant's blocks, one launch per layer, rather
    than ``dflash.denoise_blocks``: on a GPU the kernels build for, with a geometry they take
    (``_geometry``), and only where a kernel schedule was measured against the PyTorch one."""
    device = cache.k.device
    if device.type == "cpu":
        return False
    hw = hardware(device)
    if not (hw.tcgen05 or hw.gb10):
        return False
    slots = cache.k.shape[1] if cache.k.ndim == 5 else 1
    try:
        independent, _, _ = _geometry(config, cache, slots * config.block_size)
    except ValueError:
        return False
    # See docs/models/glimmer.md, "Drafter layer timings". On a GB300 the fixed grids
    # beat PyTorch both solo and with four slots. In BF16 the portable schedule on the
    # same GPU wins solo but loses with four slots. Use that as a proxy for GB10 and
    # smaller SM100 grids: keep portable batches on the PyTorch path.
    return not independent or (slots <= 4 and hw.b200_class)


def _mixed_target(
    config: MuseGlimmerTextConfig,
    packing: tuple[int, ...],
    full: bool = False,
    kv: str = BF16,
    batch: int = 0,
    tree: bool = False,
) -> TargetKernel:
    # Warpdrive roles bind a fixed set of ring endpoints at compile time.
    if not any(layer_quant.is_w4(f) for f in packing):
        cls = TargetKernel
    elif all(layer_quant.is_w4(f) for f in packing):
        cls = BatchW4Target if batch else W4OnlyTarget
    else:
        cls = W4Target
    return cls.get_or_build(
        config.rms_norm_eps,
        config.post_norm_eps,
        config.qk_scale_factor,
        packing=packing,
        full=full,
        kv=kv,
        batch=batch,
        tree=tree,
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
    if op.independent:
        sequences = op.batch if isinstance(op, TargetKernel) else cute.sym_int()
        kv = (sequences, capacity, op.nkv * 128)
        pos = make_fake_compact_tensor(Int32, (sequences,), assumed_align=4)
    else:
        kv = (capacity, op.nkv * 128)
        pos = make_fake_compact_tensor(Int64, (1,), assumed_align=8)
        if isinstance(op, (LayerKernel, TargetKernel)) and op.tree:
            pos = pos, make_fake_compact_tensor(Int32, (16, 17), assumed_align=4)

    def bf(*shape):
        return make_fake_compact_tensor(BFloat16, shape)

    def store(*shape):
        # A K or V cache: one BF16 tensor, or NVFP4 code and scale byte planes.
        if not (isinstance(op, (LayerKernel, TargetKernel)) and op.kv == NVFP4):
            return make_fake_compact_tensor(BFloat16, shape, assumed_align=16)
        *rows, width = shape
        return (
            make_fake_compact_tensor(Uint8, (*rows, width // 2)),
            make_fake_compact_tensor(Uint8, (*rows, width // KV_BLOCK), assumed_align=8),
        )

    norm = 128 if op.draft else op.h
    norms = tuple(bf(n) for n in (op.h, op.h, norm, norm))
    mixed = op.mixed
    packed_draft = isinstance(op, LayerKernel) and op.packed_draft
    if mixed:
        weights = layer_quant.signature(op.shapes, op.factors, packed_draft=packed_draft)
    else:
        weights = tuple(bf(*shape) for shape in op.shapes)
    if op.draft:
        delta = draft_conv.width(op.h), op.h
        if packed_draft:
            delta = draft_packing.delta_shape(*delta)
        weights = weights, (bf(*delta),) * 2
        norms += (bf(2, 2, op.h),) * 2
    if op.lookahead:
        matrices = weights[0] if mixed else weights
        weights = weights, matrices[: op.lookahead], Int32(1)
    compile_fn = compile_with_prefetch if isinstance(op, TargetKernel) else compile_tvm_ffi
    return compile_fn(
        op,
        weights,
        norms,
        bf(tokens, op.h),
        tuple(
            make_fake_compact_tensor(BFloat16, (tokens, width), assumed_align=op.scratch_align)
            for width in op.widths
        ),
        store(*kv),
        store(*kv),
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


def _split_grid(hw: Hardware, nq: int, nkv: int, tokens: int) -> int:
    """The grid on which a solo portable target splits its keys (``LayerKernel.split_ctas``),
    or 0 if it never does. Neither the weight formats nor the KV format change the schedule.

    Every CTA must take a key range: 8 units of 6 ranges fill GB10's 48. Other hardware
    and widths were not timed.
    """
    if not hw.gb10 or tokens != 16 or nq != nkv * layer_attention.GROUP:
        return 0
    units = nkv * tokens // layer_attention.UNIT_TOKENS
    return hw.sms if hw.sms % units == 0 else 0


def row_capacity(sms: int) -> int:
    """Bound the unrolled MMA groups to the tested schedules: eight on Spark,
    or one row per SM on larger devices."""
    return max(8 * MMA_N, sms)


def _kernel_kv(store: KVStore) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """A layer's K or V as its kernel takes it, heads flattened: BF16, or NVFP4 code and scale
    bytes."""
    if isinstance(store, torch.Tensor):
        if not store.is_contiguous() or store.data_ptr() % 16:
            raise ValueError("BF16 K/V must be contiguous and 16-byte aligned")
        return store.flatten(-2)
    # The kernels compile for compact planes at these base alignments (``compile_layer``). Check
    # the planes themselves: flattening one with padding between its heads returns a compact
    # copy, which appends would fill in place of the cache.
    for plane, align in ((store.codes, 16), (store.scales, 8)):
        if not plane.is_contiguous() or plane.data_ptr() % align:
            raise ValueError(f"NVFP4 K/V planes must be contiguous and {align}-byte aligned")
    return store.codes.flatten(-2), store.scales.view(torch.uint8).flatten(-2)


class LayerCapacityError(ValueError):
    """The cache or projection schedule cannot fit all rows in one layer launch."""


class Layers:
    """Single-stream residual stack with shared scratch. Each call mutates its embedding input.

    A sequence axis in the cache selects independent blocks. The rows of each
    block are consecutive, starting at its sequence's int32 position. Otherwise
    an int64 scalar starts one block. Callers keep every start in
    ``[0, cache.max_len - steps]`` on every replay, including idle slots
    (position zero). Device positions are not read back for a bounds check.

    B200 verification uses a 16-row block per sequence. The fixed schedule
    takes packed BF16 or ModelOpt stacks with at least one quantized projection
    per layer. Independent batches take packed BF16 or META_RECIPE, up to four
    slots. Warm it eagerly before capture: the first pass selects the resident
    grid for all recipes sharing the counters. Other widths need row-major weights.

    Eligible solo B200 and Spark targets build a second stack, ``split_ops``,
    when the cache can reach ``split_from``. Its full-attention layers use the
    variant that splits keys over many CTAs. Tree splits require BF16 KV.
    Setting ``split`` launches them (graphs keep the setting they captured).
    Both stacks are correct at any position; the split code slows a
    layer even when untaken, so callers set ``split`` from ``split_from``, the
    block start where it pays off. In a batch, each full layer makes the
    decision on-device per slot.

    Layers that a cache stores in NVFP4 (``ref.Cache.empty(kv="nvfp4")``) run kernels
    specialized for its code and scale planes (``layer_attention``).
    """

    def __init__(
        self,
        config: MuseGlimmerTextConfig | DFlash2Config,
        layers,
        cache: ref.Cache,
        tokens: int,
        taps: tuple[int, ...] = (),
        *,
        tree: bool = False,
    ):
        draft = isinstance(config, DFlash2Config)
        h, m = config.hidden_size, config.intermediate_size
        nq, nkv = config.num_attention_heads, config.num_key_value_heads
        independent, sequences, steps = _geometry(config, cache, tokens)
        self.tree = tree
        if tree and (draft or independent or tokens != 16):
            raise ValueError("Tree verification needs a solo 16-row Glimmer target")
        if len(set(taps)) != len(taps) or any(not 0 <= i < len(layers) for i in taps):
            raise ValueError("Glimmer feature taps must be distinct layer indices")
        device = planes(cache.groups[0].k)[0].device
        hw = hardware(device)
        self.gpu_arch = hw.gpu_arch
        self.ctas = hw.sms
        # A single noise block has only 128 (token, KV head) tasks. Split
        # each task across the eight compute warps even on a smaller grid.
        # A solo Glimmer token has just four attention tasks. Stripe each over eight
        # warps on Spark too, rather than scanning the entire prefix in one warp.
        spark_token = (
            hw.gb10
            and not independent
            and tokens == 1
            and (nq, nkv) == (32, 2)
            and cache.kv_format == BF16
        )
        split_kv = not independent if draft else hw.tcgen05 or spark_token
        specialized = b200_block(config, steps, device, sequences=sequences)
        batch = sequences if independent else 0
        if (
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
                batch=batch,
                **STRICT_CHECKS,
            )
        else:
            # Two 32-row Q/K/V/gate tiles per CTA on the large row-major target.
            if not draft and hw.b200_class and (nq, nkv) == (32, 2) and tokens <= 136:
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
        kvs = []  # each layer's KV storage format
        full = set()  # full-attention layer indices
        for i, layer in enumerate(layers):
            if draft:
                matrices = (
                    layer.q_proj,
                    layer.k_proj,
                    layer.v_proj,
                    layer.o_proj,
                    layer.gate_proj,
                    layer.up_proj,
                    layer.down_proj,
                )
                norms = (
                    layer.input_layernorm,
                    layer.post_attention_layernorm,
                    layer.q_norm,
                    layer.k_norm,
                    layer.attention_conv.base_kernel,
                    layer.mlp_conv.base_kernel,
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
            fmt, k, v = cache.layer(i)
            keys, values = _kernel_kv(k), _kernel_kv(v)
            kvs.append(fmt)
            packing, matrices = layer_quant.bind(matrices, self.op.shapes, device)
            if draft:
                convs = (layer.attention_conv.kernel_projection, layer.mlp_conv.kernel_projection)
                matrices = matrices, convs
            if packing:
                recipes[i] = packing
            if not local:
                full.add(i)
            self.layers.append((matrices, norms, keys, values, window, int(rope), tap))

        # A stack shares counters. Only switch schedules when every layer
        # supports the same fixed grid and publication protocol.
        self.mixed_ops = self.split_ops = ()
        self.split = False
        # A layer's kernel specializes for its weight packing and KV storage.
        settings = [(recipes.get(i, ()), kv) for i, kv in enumerate(kvs)]
        fixed_draft = draft and not taps and specialized
        if fixed_draft and not recipes and independent:
            from .draft_sm100_tmem import BatchDraftKernel

            self.op = BatchDraftKernel.get_or_build(
                config.rms_norm_eps, sequences, **STRICT_CHECKS
            )
        elif fixed_draft and not recipes:
            from .draft_sm100 import DraftKernel

            self.op = DraftKernel.get_or_build(config.rms_norm_eps, **STRICT_CHECKS)
        elif fixed_draft and len(recipes) == len(layers) and set(recipes.values()) == {(4,) * 7}:
            from .draft_sm100_quant import W4DraftKernel

            self.op = W4DraftKernel.get_or_build(
                config.rms_norm_eps, sequences if independent else 0, **STRICT_CHECKS
            )
        # GB300, 52 layers at a 64-token prefix, four slots, us/layer vs row-major:
        # 110 vs 451 for Meta NVFP4, 172 vs 402 for packed BF16. At 120K, four
        # Meta NVFP4 slots with BF16 KV took about 31.2 ms/step vs 38.8 serial
        # and 56.1 portable in the rounds another job on the GPU left alone;
        # docs/models/glimmer.md gives the slowed rounds and the method.
        elif (
            batch
            and specialized
            and not draft
            and layers
            and (
                isinstance(self.op, TargetKernel)
                or (len(recipes) == len(layers) and set(recipes.values()) == {META_RECIPE})
            )
        ):
            can_split = cache.max_len - steps >= SPLIT_MIN_KEYS
            self.mixed_ops = tuple(
                _mixed_target(config, packing, full=can_split and i in full, kv=kv, batch=batch)
                for i, (packing, kv) in enumerate(settings)
            )
            self.op = self.mixed_ops[0]
        elif recipes or NVFP4 in kvs:
            fixed = specialized and not independent and not draft and len(recipes) == len(layers)
            if fixed:
                variants = {
                    (packing, kv): _mixed_target(config, packing, kv=kv)
                    for packing, kv in set(settings)
                }
                self.op = variants[settings[0]]
            else:
                variants = {
                    (packing, kv): self.op.with_settings(packing=packing, kv=kv)
                    for packing, kv in set(settings)
                    if (packing, kv) != ((), BF16)
                }
            self.mixed_ops = tuple(variants.get(key, self.op) for key in settings)
            if draft:
                self.op = self.mixed_ops[0]
        if tree:
            self.op = self.op.with_settings(tree=True)
            self.mixed_ops = tuple(op.with_settings(tree=True) for op in self.mixed_ops)
        if (
            not draft
            and not independent
            and full
            and (not tree or NVFP4 not in kvs)
            and cache.max_len - tokens >= self.op.split_min_keys
        ):
            ops = self.mixed_ops or (self.op,) * len(layers)
            split = {}
            if isinstance(self.op, TargetKernel):
                if NVFP4 not in kvs or recipes:
                    split = {
                        (packing, kv): _mixed_target(config, packing, full=True, kv=kv, tree=tree)
                        for packing, kv in {settings[i] for i in full}
                    }
            elif grid := _split_grid(hw, nq, nkv, tokens):
                split = {settings[i]: ops[i].with_settings(split_ctas=grid) for i in full}
            if split:
                # Give a uniform stack per-layer ops too, so kernels() lists both
                # stacks and a grid retry compacts both.
                self.mixed_ops = ops
                self.split_ops = tuple(
                    split[settings[i]] if i in full else op for i, op in enumerate(ops)
                )
        if self.op.fixed_tokens is not None:
            self.ctas = self.op.ctas
        elif (
            hw.gb10
            and isinstance(self.op, LayerKernel)
            and self.op.stream_draft
            and (h, m, nq, nkv) == (6656, 19968, 32, 8)
            and len(set(settings)) == 1
        ):
            # 43 CTAs balance 128 attention tasks across three waves and the
            # 208 Down tiles across five. A full 48-CTA grid has the same wave counts.
            self.ctas = min(hw.sms, 43)
            packed = None if device.type == "meta" else draft_packing.try_pack(self.layers)
            if packed is not None:
                self.layers = packed
                self.op = self.op.with_settings(packed_draft=True)
                self.mixed_ops = (self.op,) * len(layers)
        # Size the scratch for the final kernels: a mixed stack replaces the portable one,
        # and each kernel takes a prefix of the widest kernel's scratch.
        ops = self.mixed_ops + self.split_ops or (self.op,)
        if isinstance(self.op, TargetKernel):
            # Batch and solo reuse the same counter word for BATCH_QKV and KV_READY.
            assert all(op.batch == batch for op in ops)
            if batch and not self.op.mixed:
                assert self.op.packed_smem <= hw.smem_bytes
        widths = max((op.widths for op in ops), key=len)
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
        return self.op.split_min_keys if self.split_ops else None

    def kernels(self):
        ops = dict.fromkeys(self.mixed_ops + self.split_ops or (self.op,))
        return [(compile_layer, op, self.gpu_arch) for op in ops]

    def __call__(
        self, x: torch.Tensor, pos: torch.Tensor, *, _paths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Internal _paths must come unmodified from DraftSelector.tree.

        Like pos, its contents are trusted on every replay. The final column
        is depth 0..15; each preceding path lists increasing row IDs 0..15.
        """
        paths = _paths
        if self.tree != (paths is not None):
            raise ValueError("Only a tree verifier takes a path table, and it requires one")
        if paths is not None:
            if (
                paths.shape != (16, 17)
                or paths.dtype != torch.int32
                or not paths.is_contiguous()
                or paths.device != x.device
            ):
                raise ValueError("Expected a device-local [16, 17] int32 tree path table")
            pos = pos, paths
        if self._admitting:
            refuse_capture(x.device, "Warm the Glimmer target eagerly before graph capture")
        features = (
            x[:, None, :]
            if self.op.draft and not self.ntaps
            else x.new_empty((self.tokens, max(self.ntaps, 1), self.h))
        )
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


class DraftLayers(Layers):
    """Denoise one 16-row block per cache slot, updating and returning the embedding in place.

    Slot bases and offsets are implicit in the private KV history and block row.
    Pass a single int64 start or, for a batched cache, an int32 start per slot.
    """

    def __init__(self, weights, cache: ref.Cache):
        """``weights`` are the assistant's ``dflash.DFlash2Weights``. This module leaves that
        host oracle out of its imports, and so out of every layer kernel's compile key."""
        self.slots = cache.k.shape[1] if cache.k.ndim == 5 else 1
        self.pos_dtype = torch.int32 if cache.k.ndim == 5 else torch.int64
        super().__init__(
            weights.config, weights.layers, cache, self.slots * weights.config.block_size
        )

    def __call__(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if (
            x.shape != (self.tokens, self.h)
            or x.dtype != torch.bfloat16
            or x.device != self.state.device
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            raise ValueError("DFlash-2 requires one aligned BF16 embedding block per cache slot")
        if (
            pos.shape != (self.slots,)
            or pos.dtype != self.pos_dtype
            or pos.device != x.device
            or not pos.is_contiguous()
        ):
            raise ValueError(f"DFlash-2 requires one contiguous {self.pos_dtype} start per slot")
        super().__call__(x, pos)
        return x
