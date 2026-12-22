"""Commit one DFlash context block to all assistant layers in one Warpdrive launch.

Warp 8 streams four 32-channel TMA tiles per (layer, K-or-V, head). Warps
0..7 project the context rows and store BF16 results in shared memory. The
portable kernel assigns one CTA per slot and head. On B200-class hardware a
cluster can split the head across CTAs and reuse weights across slots. Each
row block assembles its 128 channels in one CTA for RMSNorm and rotate-half
RoPE (K) or a direct copy (V), without global scratch or grid synchronization.
"""

import math
from dataclasses import dataclass

import cutlass
import torch
from attn_gym.warpdrive import (
    Cluster,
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
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, cute
from cutlass.cute.nvgpu import cpasync

from mega_decode.glimmer import layer_attention, layer_quant, ref
from mega_decode.glimmer.dflash import DFlash2Weights
from mega_decode.glimmer.dflash_config import DFlash2Config
from mega_decode.glimmer.mlp import (
    _nvfp4_tile64,
    _row_block,
    bind_commit,
    context_supported,
    projection_signature,
)
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    HEAD_DIM,
    MMA_N,
    ROWS,
    STAGE_BYTES,
    STRICT_CHECKS,
    TILE_K,
)
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.multi_gemv import dense_tile
from mega_decode.megakernel.regmath import group_reduce, load_frag
from mega_decode.megakernel.ring import box_layout, load_boxes

MAX_TOKENS = 16


def supported(config: DFlash2Config, tokens: int) -> bool:
    """Whether ``CommitKV`` and ``mlp.CommitContext`` take this assistant's verifier blocks of
    ``tokens`` rows. Other assistants commit in PyTorch (``dflash.prefill_context``)."""
    return (
        2 <= tokens <= MAX_TOKENS
        and config.head_dim == HEAD_DIM
        and context_supported(config, tokens)
    )


@dataclass(frozen=True)
class CommitKVParams:
    atoms: tuple
    tiles: tuple
    dest: StageView
    scales: tuple
    norms: tuple
    x: cute.Tensor
    positions: cute.Tensor | tuple
    freq: cute.Tensor
    keys: cute.Tensor
    values: cute.Tensor


@cute.jit
def _select_tensor(tensors, idx: Int32, align: cutlass.Constexpr = 16):
    """Select one equal-layout tensor from a compile-time tuple without copying weights."""
    if cutlass.const_expr(len(tensors) == 1):
        return tensors[0]
    ptr = tensors[0].iterator.toint()
    for i in cutlass.range_constexpr(1, len(tensors)):
        ptr = cutlass.select_(idx == i, tensors[i].iterator.toint(), ptr)
    return cute.make_tensor(
        cute.make_ptr(tensors[0].element_type, ptr, cute.AddressSpace.gmem, assumed_align=align),
        tensors[0].layout,
    )


@dataclass(frozen=True)
class _ClusterHead:
    """Write-only destination for projection tiles in the row block's first CTA."""

    ptr: cute.Pointer

    def __setitem__(self, index, value):
        # CuTe tensors don't support DSMEM stores. arch.store takes a shared
        # pointer and integer bits for st.shared::cluster.b16.
        row, col = index
        frag = cute.make_rmem_tensor((1,), BFloat16)
        frag[0] = value
        bits = cute.recast_tensor(frag, Uint16)[0]
        cute.arch.store(self.ptr + row * HEAD_DIM + col, bits, ss="cluster")


@cute.jit
def _multicast_boxes(w, atom, tiles, tile, k, mask):
    # Each row block issues its share of each box to both row blocks.
    boxes = TILE_K // BOX
    with w.produce() as handle:
        stage = handle.view("WS")
        for j in cutlass.range_constexpr(boxes):
            cute.copy(
                atom,
                tiles[None, tile, k * boxes + j],
                stage[None, j],
                tma_bar_ptr=handle.barrier,
                mcast_mask=mask,
            )
    return w


@cute.jit
def _commit_tree(state, warp, warps: cutlass.Constexpr, width: cutlass.Constexpr):
    """Return each node's assistant destination, -1 for a rejected branch.

    Every warp independently finds the same winning path. This keeps the
    commit in one launch without a grid join or a host-visible frontier.
    """
    positions, paths, drafts, verified, token, pos, out, keys, values = state
    start = Int32(positions[0])  # independent of the in-place update to pos
    lane = cute.arch.lane_idx()
    node = lane % MAX_TOKENS
    depth = paths[node, MAX_TOKENS]
    parent = paths[node, cutlass.max(0, depth - 1)]
    match = verified[parent] == drafts[cutlass.max(0, node - 1)]
    # A rejected edge links to itself. Doubling the walk four times takes
    # exactly the accepted nodes to the root, including the root itself.
    link = cutlass.select_(match, parent, node)
    for _ in cutlass.range_constexpr(4):
        link = cute.arch.shuffle_sync(link, offset=link)
    # Siblings have distinct IDs and parents precede children. Thus all
    # accepted nodes form one path and its highest index is its leaf.
    leaf = group_reduce(cutlass.max, cutlass.select_(link == 0, node, Int32(0)), MAX_TOKENS)
    last = paths[leaf, MAX_TOKENS]
    source = paths[leaf, node]
    if warp == 0:
        if lane <= last:
            out[1 + lane] = verified[source]
        if lane == 0:
            out[0] = Int64(last + 1)
            pos[0] = start + last
            token[0] = verified[leaf]

    # One thread owns each target column, including both endpoints of
    # every move. Increasing depths only read later rows: no scratch,
    # atomics or inter-warp ordering needed even for overlapping moves.
    stripes = width // 32
    for job in cutlass.range(warp, keys.shape[0] * stripes, warps, unroll=1):
        layer = job // stripes
        col = (job % stripes) * 32 + lane
        for d in cutlass.range(1, last + 1, unroll=1):
            row = cute.arch.shuffle_sync(source, offset=d)
            if row > d:
                keys[layer, start + d, col] = keys[layer, start + row, col]
                values[layer, start + d, col] = values[layer, start + row, col]
    return cutlass.select_(link == 0, start + depth, Int32(-1))


class CommitKVKernel(WarpSpecialized):
    """Split a head along cluster M, and its context rows along cluster N."""

    def __init__(
        self,
        h: int,
        nkv: int,
        layers: int,
        groups: int,
        eps: float,
        stages: int,
        factor: int = 1,
        stripes: int = 1,
        blocks: int = 1,
        tree_width: int = 0,
    ):
        self.tree_width = tree_width
        self.h, self.nkv, self.layers = h, nkv, layers
        self.groups, self.eps, self.factor = groups, eps, factor
        self.cluster = Cluster(stripes, blocks)
        self.tiles = HEAD_DIM // ROWS // stripes
        self.paired = factor == 4 and stripes == 2
        # Only the paired W4 loader multicasts. Other split heads load their own tiles.
        assert blocks == 1 or self.paired
        self.rows = groups * MMA_N
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("WS", BFloat16, align=1024)
        tma = Tma(STAGE_BYTES, multicast="n" if blocks > 1 else ())
        self.w = Ring(stages, tma, Warps, buffer={"WS": weights})
        self.smem_plan.buffer("DB", Float32, align=16)
        self.smem_plan.buffer("BUF", BFloat16, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self) -> str:
        fmt = "_nvfp4" if self.factor == 4 else ""
        split = f"_c{self.cluster.size}" if self.cluster.size > 1 else ""
        if self.tree_width:
            split += f"_tree{self.tree_width}"
        return (
            f"glimmer_commit_kv{fmt}_h{self.h}_l{self.layers}kv{self.nkv}"
            f"_g{self.groups}_s{self.w.n}{split}"
        )

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: CommitKVParams, *, w: Producer):
        w = w.views(WS=p.dest)
        cta, projection, _ = cute.arch.block_idx()
        head = cta // self.cluster.size
        _, stripe, _ = self.cluster.coords(self.cluster.rank())
        first = (head * self.cluster.m + stripe) * self.tiles
        mask = self.cluster.multicast("n").mask
        k_stages = cute.ceil_div(self.h // TILE_K, layer_quant.weight_packing(self.factor))
        for i in cutlass.range_constexpr(2 * self.layers):
            if projection == i:
                atom, tiles = p.atoms[i], p.tiles[i]
                if cutlass.const_expr(self.paired):
                    for k in cutlass.range(k_stages, unroll=1):
                        for q in cutlass.range_constexpr(2):
                            if cutlass.const_expr(self.cluster.n > 1):
                                w = _multicast_boxes(w, atom, tiles, first + q, k, mask)
                            else:
                                w = load_boxes(w, atom, tiles, first + q, k, 1, "WS")
                else:
                    for q in cutlass.range(self.tiles, unroll=1):
                        for k in cutlass.range(k_stages, unroll=1):
                            w = load_boxes(w, atom, tiles, first + q, k, 1, "WS")
        return w

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: CommitKVParams, *, w: Consumer, me: Local):
        cta, projection, slot = cute.arch.block_idx()
        head = cta // self.cluster.size
        _, stripe, block = self.cluster.coords(self.cluster.rank())
        first = stripe * self.tiles
        buf = self.buffer("BUF")
        if cutlass.const_expr(self.cluster.size > 1):
            shape = (p.x.shape[0] * p.x.shape[1], self.h)
            flat = cute.make_tensor(p.x.iterator, cute.make_ordered_layout(shape, order=(1, 0)))
            x = _row_block(flat, block, self.rows)
            remote = cute.arch.map_dsmem_ptr(buf.iterator, block * self.cluster.m)
            buf = _ClusterHead(
                cute.make_ptr(Uint16, remote.toint(), cute.AddressSpace.smem, assumed_align=16)
            )
        else:
            x = p.x[slot, None, None]
        db = self.buffer("DB")
        if cutlass.const_expr(self.factor == 1):
            for q in cutlass.range(self.tiles, unroll=1):
                w = dense_tile(w, x, buf, first + q, self.groups, False, db, self.sync, me)
        else:
            block_scale = _select_tensor(tuple(s[0] for s in p.scales), projection, align=16)
            global_scale = _select_tensor(tuple(s[1] for s in p.scales), projection, align=4)
            head_scale = cute.local_tile(block_scale, (HEAD_DIM, self.h // 16), (head, 0))
            params = ((head_scale, global_scale),)
            if cutlass.const_expr(self.paired):
                w = _nvfp4_tile64(w, x, buf, stripe, self.groups, params, db, self.sync, me)
            else:
                for q in cutlass.range(self.tiles, unroll=1):
                    w = layer_quant.quant_tile(
                        w, x, buf, first + q, self.groups, params, self.factor, db, self.sync, me
                    )
        if cutlass.const_expr(self.cluster.size == 1):
            self.sync.sync()
        return w

    @cute.jit
    def store(self, p):
        cta, projection, z = cute.arch.block_idx()
        head = cta // self.cluster.size
        layer = projection // 2
        buf = self.buffer("BUF")
        tokens = p.x.shape[1]
        if cutlass.const_expr(self.cluster.size > 1):
            _, _, block = self.cluster.coords(self.cluster.rank())
            base = block * self.rows
            count = cutlass.min(self.rows, p.x.shape[0] * tokens - base)
        else:
            base, count = z * tokens, tokens
        lane = cute.arch.lane_idx()
        norm = _select_tensor(p.norms, layer, align=16)
        if cutlass.const_expr(self.tree_width != 0):
            warp = (projection * self.nkv + head) * COMPUTE_WARPS + cute.arch.warp_idx()
            dest = _commit_tree(
                p.positions, warp, 2 * self.layers * self.nkv * COMPUTE_WARPS, self.tree_width
            )
        for t in cutlass.range(cute.arch.warp_idx(), count, COMPUTE_WARPS, unroll=1):
            if cutlass.const_expr(self.tree_width != 0):
                pos = Int64(cute.arch.shuffle_sync(dest, offset=t))
            else:
                pos = p.positions[base + t]
            if (pos >= 0) & (pos < p.keys.shape[2]):
                slot = (base + t) // tokens if cutlass.const_expr(self.cluster.size > 1) else z
                if projection % 2 != 0:
                    dst = p.values[layer, slot, pos, head, None]
                    frag = load_frag(buf[t, None], 4 * lane, 4)
                    cute.autovec_copy(frag, cute.local_tile(dst, (4,), (lane,)))
                else:
                    layer_attention._norm_rope(
                        buf[t, None],
                        p.keys[layer, slot, pos, head, None],
                        0,
                        lane,
                        pos,
                        p.freq,
                        norm,
                        self.eps,
                        1.0,
                        Int32(1),
                    )

    @cute.kernel
    def kernel(self, atoms, sources, scales, norms, x, positions, freq, keys, values):
        self.begin_roles(
            layouts={
                "WS": box_layout(self.w.n),
                "DB": cute.make_layout(DBUF_FLOATS),
                "BUF": cute.make_ordered_layout((self.rows, HEAD_DIM), order=(1, 0)),
            }
        )
        share = self.cluster.multicast("n")
        parts = [
            tma_partition_tiles(
                atom,
                self.buffer("WS"),
                cute.local_tile(src, (ROWS, BOX), (None, None)),
                2,
                multicast=share,
            )
            for atom, src in zip(atoms, sources)
        ]
        stage = parts[0][0]
        dest = StageView(stage, axis=cute.rank(stage) - 1)
        params = CommitKVParams(
            atoms,
            tuple(p[1] for p in parts),
            dest,
            scales,
            norms,
            x,
            positions,
            freq,
            keys,
            values,
        )
        # Warpdrive's cluster barriers bracket all remote stores. After the exit
        # barrier only the local owner reads BUF; the other CTAs may retire.
        self.run_roles(params)
        if (cute.arch.warp_idx() < COMPUTE_WARPS) & (
            cute.arch.block_idx()[0] % self.cluster.m == 0
        ):
            self.store(params)

    @cute.jit
    def __call__(
        self,
        weights: tuple,
        norms: tuple,
        x: cute.Tensor,
        positions: cute.Tensor | tuple,
        freq: cute.Tensor,
        keys: cute.Tensor,
        values: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.factor != 1):
            matrices, scales = weights
        else:
            matrices, scales = weights, ()
        if cutlass.const_expr(self.cluster.n > 1):
            layout = box_layout()
            op = cpasync.CopyBulkTensorTileG2SMulticastOp()
            parts = [
                cpasync.make_tiled_tma_atom(
                    op, w, layout, layout.shape, num_multicast=self.cluster.n
                )
                for w in matrices
            ]
        else:
            parts = [layer_quant.projection_atom(w) for w in matrices]
        slots = 1 if cutlass.const_expr(self.cluster.size > 1) else x.shape[0]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
            scales,
            norms,
            x,
            positions,
            freq,
            keys,
            values,
        ).launch(
            **self.launch_config(grid=(self.nkv * self.cluster.size, 2 * self.layers, slots)),
            stream=stream,
        )


@jit_cache
def compile_commit_kv(op: CommitKVKernel, gpu_arch: str):
    rows = op.nkv * HEAD_DIM
    sequences = cute.sym_int()
    tokens = cute.sym_int()
    capacity = cute.sym_int()
    weights = projection_signature(rows, op.h, 2 * op.layers, op.factor)
    norms = tuple(make_fake_compact_tensor(BFloat16, (HEAD_DIM,)) for _ in range(op.layers))
    x = make_fake_compact_tensor(BFloat16, (sequences, tokens, op.h))
    positions = cute.runtime.make_fake_tensor(
        Int64, (cute.sym_int(),), stride=(cute.sym_int64(),), assumed_align=8
    )
    if op.tree_width:
        width = op.tree_width

        def target_plane():
            return cute.runtime.make_fake_tensor(
                BFloat16,
                (cute.sym_int(), cute.sym_int(), width),
                stride=(cute.sym_int64(divisibility=width), width, 1),
                assumed_align=16,
            )

        tensor = make_fake_compact_tensor
        positions = (
            positions,
            tensor(Int32, (16, 17), assumed_align=4),
            tensor(Int64, (15,), assumed_align=8),
            tensor(Int64, (16,), assumed_align=8),
            tensor(Int64, (1,), assumed_align=8),
            tensor(Int32, (1,), assumed_align=4),
            tensor(Int64, (17,), assumed_align=8),
            target_plane(),
            target_plane(),
        )
    freq = make_fake_compact_tensor(Float32, (HEAD_DIM // 2,), assumed_align=4)
    kv_stride = (
        cute.sym_int64(divisibility=rows),
        cute.sym_int64(divisibility=rows),
        rows,
        HEAD_DIM,
        1,
    )
    keys = cute.runtime.make_fake_tensor(
        BFloat16,
        (op.layers, sequences, capacity, op.nkv, HEAD_DIM),
        stride=kv_stride,
        assumed_align=16,
    )
    values = cute.runtime.make_fake_tensor(
        BFloat16,
        (op.layers, sequences, capacity, op.nkv, HEAD_DIM),
        stride=kv_stride,
        assumed_align=16,
    )
    return compile_tvm_ffi(
        op,
        weights,
        norms,
        x,
        positions,
        freq,
        keys,
        values,
        gpu_arch=gpu_arch,
    )


class CommitKV:
    """Project ``tokens`` normalized BF16 context rows per sequence into its draft cache."""

    def __init__(
        self,
        model: DFlash2Weights,
        cache: ref.Cache,
        tokens: int,
        *,
        target: ref.Cache | None = None,
    ):
        config = model.config
        self.h, self.nkv = config.hidden_size, config.num_key_value_heads
        self.layers = config.num_hidden_layers
        if not 2 <= tokens <= MAX_TOKENS or tokens > cache.max_len:
            raise ValueError("DFlash commit requires 2..16 rows within cache capacity")
        if config.head_dim != HEAD_DIM or self.h % TILE_K:
            raise ValueError("DFlash commit requires 128-wide heads and 256-wide tiles")
        if self.layers < 1:
            raise ValueError("DFlash commit requires at least one layer")
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError("DFlash commit requires default RoPE")
        self.cache, self.tokens = cache, tokens
        self.sequences = cache.k.shape[1] if cache.k.ndim == 5 else 1
        device = cache.k.device
        hw = hardware(device)
        self.gpu_arch = hw.gpu_arch

        projections = tuple(p for layer in model.layers for p in (layer.k_proj, layer.v_proj))
        factor, self._weights = bind_commit(projections, device)
        self.freq = model.inv_freq
        self.norms = tuple(layer.k_norm for layer in model.layers)
        self._keys = cache.k.unsqueeze(1) if cache.k.ndim == 4 else cache.k
        self._values = cache.v.unsqueeze(1) if cache.v.ndim == 4 else cache.v
        if any(t.device != device or t.data_ptr() % 16 for t in (*self.norms, cache.k, cache.v)):
            raise ValueError(f"expected aligned K norms and cache on {device}")
        if self.sequences * tokens * self.h >= 2**31:
            raise ValueError("DFlash context rows need int32 offsets")
        # Only 80 heads (including V). Split each to fill the GPU, sharing
        # weights across slots. Three long slots already fit the per-slot
        # grid in one wave on GB300, and larger batches lose to multicast cost.
        full = hw.b200_class and (self.h, self.nkv, self.layers) == (6656, 8, 5)
        rows = self.sequences * tokens
        stripes = blocks = 1
        if full and (rows <= 32 or (self.sequences >= 4 and rows <= 64)):
            if factor == 4:
                stripes = 2  # One pair of W4 tiles per CTA, at most 32 rows.
                blocks = math.ceil(rows / 32)
            else:
                stripes = 2 if rows <= 24 else 4
        self.stages = 6 if full and (stripes > 1 or tokens == MAX_TOKENS) else 2
        self.op = CommitKVKernel.get_or_build(
            self.h,
            self.nkv,
            self.layers,
            math.ceil((rows if stripes > 1 else tokens) / (blocks * MMA_N)),
            config.rms_norm_eps,
            self.stages,
            factor=factor,
            stripes=stripes,
            blocks=blocks,
            **STRICT_CHECKS,
        )

        self.target = None
        if target is not None:
            if (
                self.sequences != 1
                or tokens != MAX_TOKENS
                or target.kv_format != "bf16"
                or target.k.ndim != 4
                or target.k.shape[-1] != HEAD_DIM
                or target.k.device != device
                or target.max_len > cache.max_len
            ):
                raise ValueError("Tree commit needs a solo 16-row block and matching BF16 caches")
            width = target.k.shape[-2] * HEAD_DIM
            for plane in (target.k, target.v):
                # Slot views may skip other sequences between layers, but
                # flattening padded heads would compact a copy, not the cache.
                if (
                    not plane[0].is_contiguous()
                    or plane.data_ptr() % 16
                    or plane.stride(0) % width
                    or plane.stride(0) < plane[0].numel()
                ):
                    raise ValueError("Tree commit needs compact, aligned target K/V layers")
            self.target = target.k.flatten(2), target.v.flatten(2)
            self.op = self.op.with_settings(tree_width=width)

    def kernels(self) -> list[tuple]:
        return [(compile_commit_kv, self.op, self.gpu_arch)]

    def __call__(
        self, context: torch.Tensor, positions: torch.Tensor, *, _tree: tuple | None = None
    ) -> None:
        """Commit a linear block or the greedy path through 16 tentative target rows.

        Internal _tree state is (paths, drafts, verified, token, pos, out).
        Only pass unmodified DraftSelector.tree output: paths index device
        memory without bounds checks. Reserve 16 rows from positions[0] on
        every replay, exactly as for the preceding target pass.
        """
        rows = self.sequences * self.tokens
        if (
            context.shape != (rows, self.h)
            or context.dtype != torch.bfloat16
            or not context.is_contiguous()
            or context.device != self.cache.k.device
        ):
            raise ValueError(f"expected contiguous BF16 context [{rows}, {self.h}]")
        if context.data_ptr() % 16:
            raise ValueError("DFlash context rows must be 16-byte aligned")
        if (
            positions.shape != (rows,)
            or positions.dtype != torch.long
            or positions.device != context.device
        ):
            raise ValueError(f"expected device int64 positions [{rows}]")
        if (_tree is not None) != (self.target is not None):
            raise ValueError("The target cache and tree state are required together")
        if _tree is not None:
            positions = (positions, *_tree, *self.target)
        compile_commit_kv(self.op, self.gpu_arch)(
            self._weights,
            self.norms,
            context.view(self.sequences, self.tokens, self.h),
            positions,
            self.freq,
            self._keys,
            self._values,
        )
