"""One cooperative launch for Qwen4's MLP half, including both ends of its stream mixer.

After the mixer rows, the load warp streams 32 x 256 tiles through the weight ring to the
8 compute warps. Router tiles publish bf16 logits; one warp routes on device and publishes
ascending IDs and weights. The shared expert's weights do not depend on routing. Each routed
gate/up tile reads 16 pairs from its selected expert. BF16 pairs interleave through TMA.
FP8 experts keep their E4M3 codes and FP32 128 x 128 block scales. With ``stream_fp8``
(SM100, W8A8) TMA streams the codes, two per BF16 cell, so a 16 KiB stage holds
32 rows of 512 codes. A routed slot gathers its input as per-token E4M3 code values and block
scales (``block_fp8``) and multiplies codes. Otherwise (GB10, W8A16) the compute warps load
codes directly from checkpoint layout and round each scaled weight to BF16 before gemv_tile's
FMA order and reduction, so they match BF16 experts expanded the same way. The down rows share
one tagged input per slot and publish rounded, weighted columns. The inject rows sum those
columns in ascending slot order, so waiting for routed columns cannot stall the shared expert's
next tile; W8A8 sums the routed columns in FP32 and rounds once before the shared expert's.
Every polled payload carries its epoch.
"""

import cutlass
import torch
from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, cute

from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    ROWS,
    ROWS_PER_WARP,
    STRICT_CHECKS,
    TILE_K,
)
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.gemv import gemv_tile, owns_pair, owns_row, pair_value, reduce_tile
from mega_decode.megakernel.regmath import bf16_round, bf16x8_to_f32, load_tile, swiglu
from mega_decode.megakernel.ring import load_tiles, ring_stages
from mega_decode.megakernel.tagged import fetch, publish
from mega_decode.qwen4 import common, geometry
from mega_decode.qwen4.block_fp8 import STAGE_K, fp8_block, fp8_tile, lane_block
from mega_decode.qwen4.moe_kernel import (
    route_slot,
    shared_gate_weight,
)
from mega_decode.qwen4.ref import FP8_BLOCK

ROUTER, ROUTE, GATEUP, DOWN = range(16, 20)
DOWN_TILES = 4  # one activation gather for 128 output rows of the same expert


class MlpRows:
    """The MLP body of either an MLP-only launch or a whole layer visit."""

    fp8 = stream_fp8 = False
    body_names = (
        "w_router", "w_gate_up", "w_down", "w_shared_gate", "w_shared_up", "w_shared_down",
        "w_shared_scalar", "gate_up_scale", "down_scale",
    )  # fmt: skip

    def init_mlp(self, width: int, experts: int, top_k: int):
        if width <= 0 or width % TILE_K or width > 4 * self.hidden:
            raise ValueError("expert intermediate width must fit the mixer input and tile by 256")
        if not 1 <= top_k <= min(experts, 32) or experts > 256:
            raise ValueError("expected top-k <= 32 over at most 256 experts")
        if 2 * experts * width * self.hidden >= 2**31:
            raise ValueError("per-layer expert offsets must fit in int32")
        if self.stream_fp8 and not self.fp8:
            raise ValueError("only FP8 experts stream as E4M3 codes")
        self.width, self.experts, self.top_k = width, experts, top_k
        parts = self.hidden // TILE_K
        self.router_rows = max(4, ROWS // parts) if parts in (4, 8, 16, 32) else ROWS
        self.router_tiles = (experts + self.router_rows - 1) // self.router_rows
        if self.stream_fp8:
            self.smem_plan.buffer("x_scale", Float32, align=16)

    def body_layouts(self) -> dict:
        if not self.stream_fp8:
            return {}
        return {"x_scale": cute.make_layout((x_scale_count(self.hidden, self.width),))}

    @property
    def routed_k(self) -> int:
        """Columns of a routed expert row per weight stage."""
        return STAGE_K if self.stream_fp8 else TILE_K

    def routed_stages(self, k: int) -> int:
        """Stages of a routed row of ``k`` columns. TMA zero-fills a streamed row's last
        stage beyond an odd 256-column tail, which its compute warps skip."""
        return -(-k // self.routed_k)

    def fake_body_args(self) -> tuple:
        h, i, e = self.hidden, self.width, self.experts
        fake = make_fake_compact_tensor
        dtype = Float8E4M3FN if self.fp8 else BFloat16
        args = (
            fake(BFloat16, (e, h)), fake(dtype, (e, 2 * i, h)), fake(dtype, (e, h, i)),
            fake(BFloat16, (i, h)), fake(BFloat16, (i, h)), fake(BFloat16, (h, i)),
            fake(BFloat16, (1, h)),
        )  # fmt: skip
        if self.fp8:
            b = FP8_BLOCK
            args += (fake(Float32, (e, 2 * i // b, h // b)), fake(Float32, (e, h // b, i // b)))
        return args

    def body_scratch(self) -> dict[str, int]:
        return {
            "y": self.hidden,
            "router_logits": self.experts,
            "expert_ids": self.top_k,
            "route_weights": self.top_k + 1,
            "activations": (self.top_k + 1) * self.width,
            "weighted_down": (self.top_k + 1) * self.hidden,
        }

    def body_rows(self) -> list[list[int]]:
        h, i, k = self.hidden, self.width, self.top_k
        rows = [[ROUTER, t, 0] for t in range(self.router_tiles)]
        # The shared slot can start before routing finishes; routed gate/up slots follow it.
        rows.extend([GATEUP, t, k] for t in range(i // ROWS))
        rows.extend([GATEUP, t, s] for s in range(k) for t in range(2 * i // ROWS))
        rows.extend([DOWN, t, s] for s in range(k + 1) for t in range(0, h // ROWS, DOWN_TILES))
        return rows

    def body_matrices(self, body) -> tuple:
        router, gu, down, shared_gate, shared_up, shared_down, _ = body[:7]
        i, h, e = self.width, self.hidden, self.experts
        if cutlass.const_expr(self.router_rows != ROWS):
            router = cute.make_tensor(
                router.iterator, cute.make_layout((e * h // TILE_K, TILE_K), stride=(TILE_K, 1))
            )
        if self.fp8 and not self.stream_fp8:
            return router, shared_gate, shared_up, shared_down
        if self.stream_fp8:
            gu, down = cute.recast_tensor(gu, BFloat16), cute.recast_tensor(down, BFloat16)
        hk, ik = h * TILE_K // self.routed_k, i * TILE_K // self.routed_k  # BF16 cells
        # Row 2*j+f of expert e is physical row f*I+j of the (E,2I,H) gate/up tensor.
        pairs = cute.make_layout(((2, i, e), hk), stride=((i * hk, hk, 2 * i * hk), 1))
        flat = cute.make_layout((e * h, ik), stride=(ik, 1))
        return (
            router, cute.make_tensor(gu.iterator, pairs), cute.make_tensor(down.iterator, flat),
            shared_gate, shared_up, shared_down,
        )  # fmt: skip

    @cute.jit
    def load_body(self, p, w, op, a, b, epoch, me):
        h_tiles = self.hidden // TILE_K
        if op == ROUTER:
            if cutlass.const_expr(self.router_rows != ROWS):
                stages = self.router_rows * h_tiles // ROWS
                for t in cutlass.range_constexpr(stages):
                    tile = a * stages + t
                    if cutlass.const_expr(self.experts % self.router_rows):
                        # A wholly padded stage still needs a matching produce/consume.
                        tile = cutlass.min(tile, (self.experts * h_tiles - 1) // ROWS)
                    w = load_tiles(w, p.atoms[0], p.tiles[0], tile, 0, 1, "W")
            else:
                w = load_tiles(w, p.atoms[0], p.tiles[0], a, 0, h_tiles, "W")
        elif op >= GATEUP:
            n = self.width // TILE_K
            if b == self.top_k:
                if op == GATEUP:
                    w = load_tiles(w, p.atoms[-3], p.tiles[-3], a, 0, h_tiles, "W")
                    w = load_tiles(w, p.atoms[-2], p.tiles[-2], a, 0, h_tiles, "W")
                else:
                    for t in cutlass.range_constexpr(DOWN_TILES):
                        w = load_tiles(w, p.atoms[-1], p.tiles[-1], a + t, 0, n, "W")
            else:
                if cutlass.const_expr(not self.fp8 or self.stream_fp8):
                    expert = Int32(common.tagged_value(p.expert_ids, b, epoch))
                    if op == GATEUP:
                        tile = expert * (2 * self.width // ROWS) + a
                        stages = self.routed_stages(self.hidden)
                        w = load_tiles(w, p.atoms[1], p.tiles[1], tile, 0, stages, "W")
                    else:
                        for t in cutlass.range_constexpr(DOWN_TILES):
                            tile = expert * (self.hidden // ROWS) + a + t
                            stages = self.routed_stages(self.width)
                            w = load_tiles(w, p.atoms[2], p.tiles[2], tile, 0, stages, "W")
        return w

    @cute.jit
    def select(self, p, epoch, lane):
        n = (self.experts + 31) // 32
        scores = cute.make_rmem_tensor((n,), Float32)
        top = -Float32.inf
        # One warp-uniform poll, including the test model's ragged final router tile.
        segments = [
            (p.router_logits, cutlass.min(i * 32 + lane, self.experts - 1), 1) for i in range(n)
        ]
        fetch(segments, scores, epoch, uniform=True, backoff=BACKOFF_NS)
        for i in cutlass.range_constexpr(n):
            scores[i] = cutlass.select_(i * 32 + lane < self.experts, scores[i], -Float32.inf)
            top = cutlass.max(top, scores[i])
        slot, mine, prob, kept = route_slot(scores, top, self.experts, self.top_k, lane)
        if lane < self.top_k:
            publish(p.expert_ids, slot, Float32(mine), epoch)
            publish(p.route_weights, slot, bf16_round(prob / kept), epoch)

    @cute.jit
    def body_output(self, p, col, epoch):
        vals = cute.make_rmem_tensor((self.top_k + 1,), Float32)
        segments = [(p.weighted_down, s * self.hidden + col, 1) for s in range(self.top_k + 1)]
        fetch(segments, vals, epoch, uniform=True, backoff=BACKOFF_NS)
        total = Float32(0)
        if cutlass.const_expr(self.stream_fp8):
            for s in cutlass.range_constexpr(self.top_k):
                total = total + vals[s]
            total = bf16_round(bf16_round(total) + vals[self.top_k])
        else:
            for s in cutlass.range_constexpr(self.top_k + 1):
                total = bf16_round(total + vals[s])
        publish(p.y, col, total, epoch)
        return total

    @cute.jit
    def project_router(self, p, w, tile, epoch, me):
        # A 16 KiB TMA stage covers complete rows when the hidden size tiles it.
        # Keep the wide generic GEMV for other shapes. Both use the staged GEMV's
        # even/odd FMA chains and descending warp butterfly before rounding.
        parts = self.hidden // TILE_K
        if cutlass.const_expr(self.router_rows != ROWS):
            per_stage = ROWS // parts
            for t in cutlass.range_constexpr(self.router_rows // per_stage):
                with w.consume() as slot:
                    stage = slot.view("W")
                    if (me.warp >= t * per_stage) & (me.warp < (t + 1) * per_stage):
                        lo, hi = Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(self.hidden // TILE_K):
                            row = (me.warp % per_stage) * parts + k
                            weight = bf16x8_to_f32(load_tile(stage[row, None], me.lane, 8))
                            x = bf16x8_to_f32(load_tile(p.xs[0, None], k * 32 + me.lane, 8))
                            for j in cutlass.range_constexpr(0, 8, 2):
                                lo, hi = cute.arch.fma_packed_f32x2(
                                    (weight[j], weight[j + 1]), (x[j], x[j + 1]), (lo, hi)
                                )
                        value = lo + hi
                        for k in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_bfly(value, offset=16 >> k)
                        expert = tile * self.router_rows + me.warp
                        if (me.lane == 0) & (expert < self.experts):
                            publish(p.router_logits, expert, bf16_round(value), epoch)
        else:
            value, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
            expert = tile * ROWS + row
            if owns_row(me.lane) & (expert < self.experts):
                publish(p.router_logits, expert, bf16_round(value), epoch)
        return w

    @cute.jit
    def expert_tile(self, p, w, tile, expert, me, gate_up: cutlass.Constexpr):
        k = self.hidden if gate_up else self.width
        value, row = Float32(0), Int32(0)
        if cutlass.const_expr(self.stream_fp8):
            if expert >= 0:
                value, row, w = self.stream_tile(p, w, tile, expert, me, gate_up)
            else:
                value, row, w = gemv_tile(w, p.xs, 0, k // TILE_K, me.warp, me.lane)
        elif cutlass.const_expr(self.fp8):
            if expert >= 0:
                if cutlass.const_expr(gate_up):
                    weights, scales = p.w_gate_up, p.gate_up_scale
                else:
                    weights, scales = p.w_down, p.down_scale
                acc = cute.make_rmem_tensor((ROWS_PER_WARP, 2), Float32)
                acc.fill(0.0)
                first = tile * ROWS + me.warp * ROWS_PER_WARP
                for kt in cutlass.range(k // TILE_K, unroll_full=True):
                    vec = kt * 32 + me.lane
                    x = bf16x8_to_f32(load_tile(p.xs[0, None], vec, 8))
                    for r in cutlass.range_constexpr(ROWS_PER_WARP):
                        # Match the BF16 TMA interleave, but index scales in physical rows.
                        if cutlass.const_expr(gate_up):
                            row = (first + r) // 2 + (r % 2) * self.width
                        else:
                            row = first + r
                        scale = scales[expert, row // FP8_BLOCK, vec * 8 // FP8_BLOCK]
                        raw = load_tile(weights[expert, row, None], vec, 8)
                        v = (raw.load().to(Float32) * scale).to(BFloat16).to(Float32)
                        lo, hi = acc[r, 0], acc[r, 1]
                        for j in cutlass.range_constexpr(0, 8, 2):
                            lo, hi = cute.arch.fma_packed_f32x2(
                                (v[j], v[j + 1]), (x[j], x[j + 1]), (lo, hi)
                            )
                        acc[r, 0], acc[r, 1] = lo, hi
                value, row = reduce_tile(acc, me.warp, me.lane)
            else:
                value, row, w = gemv_tile(w, p.xs, 0, k // TILE_K, me.warp, me.lane)
        else:
            value, row, w = gemv_tile(w, p.xs, 0, k // TILE_K, me.warp, me.lane)
        return value, row, w

    @cute.jit
    def stream_tile(self, p, w, tile, expert, me, gate_up: cutlass.Constexpr):
        """``block_fp8.fp8_tile`` of a routed E4M3 tile against the input codes in X."""
        k = self.hidden if gate_up else self.width
        if cutlass.const_expr(gate_up):
            # A tile's 16 gate and 16 up rows each lie in one 128-row scale block.
            scales, gate = p.gate_up_scale, tile * (ROWS // 2) // FP8_BLOCK
            blocks = [gate + r % 2 * (self.width // FP8_BLOCK) for r in range(ROWS_PER_WARP)]
        else:
            scales, blocks = p.down_scale, [tile * ROWS // FP8_BLOCK] * ROWS_PER_WARP
        stages = self.routed_stages(k)
        w_scales = cute.make_rmem_tensor((ROWS_PER_WARP, stages), Float32)
        for r in cutlass.range_constexpr(ROWS_PER_WARP):
            for st in cutlass.range_constexpr(stages):
                w_scales[r, st] = scales[expert, blocks[r], lane_block(st, me.lane, k)]
        return fp8_tile(w, p.xs, 0, self.buffer("x_scale"), w_scales, k, me.warp, me.lane)

    @cute.jit
    def gather_input(self, src, size: cutlass.Constexpr, expert, epoch, me):
        """``gather_row``, or for a streamed routed slot its E4M3 code values in X and its
        block scales in ``x_scale``, eight columns a thread and a block over 16 lanes."""
        if cutlass.const_expr(self.stream_fp8):
            if expert >= 0:
                self.csync.sync()
                chunks = size // 8
                xs, scales = self.buffer("xs"), self.buffer("x_scale")
                for r in cutlass.range_constexpr(cute.ceil_div(chunks, COMPUTE_THREADS)):
                    c = r * COMPUTE_THREADS + me.tid
                    if c < chunks:  # whole warps: ``size`` is a multiple of 256
                        values = cute.make_rmem_tensor((8,), Float32)
                        segments = [(src, 8 * c, 4), (src, 8 * c + 4, 4)]
                        fetch(segments, values, epoch, uniform=True, backoff=BACKOFF_NS)
                        words, _, scale = fp8_block([values[e] for e in range(8)])
                        packed = cute.make_rmem_tensor((4,), Int32)
                        for j in cutlass.range_constexpr(4):
                            packed[j] = words[j]
                        cute.autovec_copy(
                            cute.recast_tensor(packed, BFloat16),
                            cute.local_tile(xs[0, None], (8,), (c,)),
                        )
                        if me.lane % 16 == 0:
                            scales[c // 16] = scale
                self.csync.sync()
            else:
                self.gather_row(src, size, epoch, me)
        else:
            self.gather_row(src, size, epoch, me)

    @cute.jit
    def compute_body(self, p, w, op, a, b, epoch, me):
        # The shared expert always consumes the BF16 ring. Fetch a routed ID once for
        # all four down tiles, just as the load warp does for TMA routed weights.
        if cutlass.const_expr(self.fp8):
            expert = Int32(-1)
            if (op >= GATEUP) & (b < self.top_k):
                expert = Int32(common.tagged_value(p.expert_ids, b, epoch))
        else:
            expert = None
        if op == ROUTER:
            self.gather_row(p.mixed, self.hidden, epoch, me)
            w = self.project_router(p, w, a, epoch, me)
            # Only the last tile can poll all logits without waiting on a later tile
            # dealt to its own CTA. The shared scalar depends only on the mixed input.
            if (a == self.router_tiles - 1) & (me.warp == 7):
                self.select(p, epoch, me.lane)
            if (a == 0) & (me.warp == 0):
                scalar = shared_gate_weight(p.xs[0, None], p.w_shared_scalar, self.hidden,
                                            me.lane)  # fmt: skip
                if me.lane == 0:
                    publish(p.route_weights, self.top_k, Float32(scalar), epoch)
        elif op == DOWN:
            src = cute.make_tensor(p.activations.iterator + b * self.width,
                                   cute.make_layout((self.width,)))  # fmt: skip
            self.gather_input(src, self.width, expert, epoch, me)
            weight = cute.make_rmem_tensor((1,), Float32)
            fetch([(p.route_weights, b, 1)], weight, epoch, uniform=True)
            for t in cutlass.range_constexpr(DOWN_TILES):
                v, row, w = self.expert_tile(p, w, a + t, expert, me, False)
                if owns_row(me.lane):
                    col = (a + t) * ROWS + row
                    term = bf16_round(bf16_round(v) * weight[0])
                    publish(p.weighted_down, b * self.hidden + col, term, epoch)
        else:
            self.gather_input(p.mixed, self.hidden, expert, epoch, me)
            v, row, w = self.expert_tile(p, w, a, expert, me, True)
            if b < self.top_k:
                up = pair_value(v)
                if owns_pair(me.lane):
                    col = b * self.width + (a * ROWS + row) // 2
                    publish(p.activations, col, Float32(swiglu(v, up)), epoch)
            else:
                up, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
                if owns_row(me.lane):
                    col = b * self.width + a * ROWS + row
                    publish(p.activations, col, Float32(swiglu(v, up)), epoch)
        return w


class MlpKernel(MlpRows, common.HalfKernel):
    def __init__(
        self,
        hidden: int,
        rank: int,
        eps: float,
        width: int,
        experts: int,
        top_k: int,
        stages: int,
        fp8: bool,
        stream_fp8: bool = False,
    ):
        super().__init__(hidden, rank, eps, stages)
        self.fp8, self.stream_fp8 = fp8, stream_fp8
        self.init_mlp(width, experts, top_k)

    def get_name(self) -> str:
        name = f"qwen4_mlp_half_h{self.hidden}_r{self.rank}_i{self.width}_e{self.experts}k{self.top_k}"
        return name + fp8_suffix(self)


def fp8_suffix(op) -> str:
    return "_fp8a" if op.stream_fp8 else "_fp8" if op.fp8 else ""


def x_scale_count(hidden: int, width: int) -> int:
    """Block scales of a streamed W8A8 routed input."""
    return max(hidden, width) // FP8_BLOCK


def body_args(w, fp8=False) -> tuple:
    args = (
        w.router,
        w.gate_up,
        w.down,
        w.shared_gate,
        w.shared_up,
        w.shared_down,
        w.shared_expert_gate,
    )
    if fp8:
        args += (w.gate_up_scale, w.down_scale)
    return args


@jit_cache
def compile_mlp_half(op: MlpKernel, gpu_arch: str):
    return common.compile_halves(op, gpu_arch)


class MlpHalf:
    """MLP mixer, routed and shared experts, and stream injection in one resident grid.

    Calls on the same instance must be stream ordered. ``h`` and ``h_out`` are disjoint
    contiguous bf16 stream vectors of ``hc_size``; weights are in checkpoint layout.
    """

    def __init__(self, config, *, device: torch.device, checked=False, fp8=False):
        if config.hc_count != 4 or not config.norm_topk_prob:
            raise ValueError("MLP half requires four streams and renormalized routing")
        if config.moe_intermediate_size != config.shared_intermediate_size:
            raise ValueError("shared and routed experts must have equal widths")
        # Direct (GB10) FP8 routed weights bypass the ring; streamed codes share it.
        # Size the ring's stages for the device.
        fixed = common.mixer_smem_bytes(config.hidden_size, config.hc_lowrank)
        stream_fp8 = fp8 and geometry.streams_fp8(device)
        if stream_fp8:
            fixed += 4 * x_scale_count(config.hidden_size, config.moe_intermediate_size)
        hw = hardware(device)
        self.gpu_arch = hw.gpu_arch
        fit = ring_stages(fixed, None, smem_bytes=hw.smem_bytes, min_stages=1)
        op = MlpKernel.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            min(config.hidden_size // TILE_K, fit),
            fp8,
            stream_fp8,
            checked=checked,
            **STRICT_CHECKS,
        )
        self.launch = common.launch_of(
            op, lambda ctas: common.half_rows(op, op.body_rows()), device
        )

    def kernels(self) -> list[tuple]:
        return [(compile_mlp_half, self.launch.op, self.gpu_arch)]

    def __call__(self, hc, moe, h, h_out, *, generation_slot=None) -> None:
        common.run_halves(
            compile_mlp_half,
            self.launch,
            self.gpu_arch,
            (hc,),
            (body_args(moe, self.launch.op.fp8),),
            h,
            h_out,
            generation_slot=generation_slot,
        )
