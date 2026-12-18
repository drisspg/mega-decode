"""Qwen4 verified block MLP with a warp-specialized TMA weight ring.

A cooperative CTA runs one dependency-ordered instruction list. Warp 8 streams 32 × 256 BF16
weights per stage, or 32 × 512 packed E4M3 weights for SM100 routed experts. Warps 0–7
multiply weights and activations for all tokens using mma.sync: BF16, or for SM100 routed
experts (W8A8) E4M3 PTX operands against per-token dynamically quantized inputs. LOW
normalizes each HC stream and MIX produces pairs of tiles. The router publishes logits with
their epoch; before its first routed item each CTA ranks the same logits and shares its
compact expert union with its load warp. The shared expert needs no routing decision.

GU activations and DOWN terms cross CTAs as (bf16-rounded value, epoch) words. Only the
first routed GU item publishes the token-to-slot map and routing weights for INJECT. It
releases their flag after both roles join; INJECT acquires it and visits a token's slots
in ascending expert order, rounding each weighted contribution to bf16. BF16 also rounds after
every addition; W8A8 sums the routed contributions in FP32, then rounds once before the BF16
shared-expert addition.
"""

import cutlass
import torch
from attn_gym.warpdrive import NamedBarrier
from cutlass import BFloat16, Float32, Int32, Int64, cute

from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    MMA_N,
    ROWS,
    STRICT_CHECKS,
    TILE_K,
)
from mega_decode.megakernel.multi_gemv import finish, lane_units, mma_unit, tile_rows
from mega_decode.megakernel.regmath import bf16_round, load_frag, load_vec, load_words16, swiglu
from mega_decode.megakernel.ring import load_boxes
from mega_decode.megakernel.tagged import fetch, publish
from mega_decode.qwen4 import geometry, mlp_half
from mega_decode.qwen4.block_fp8 import STAGE_K, multiply_fp8, store_fp8_chunk
from mega_decode.qwen4.moe_kernel import (
    route_slot,
    shared_gate_weight,
)
from mega_decode.qwen4.ref import FP8_BLOCK
from mega_decode.qwen4.tma_block_common import (
    STREAMS,
    TmaBlockHalf,
    TmaBlockKernel,
    block_stages,
    input_bytes,
)

ROUTER, GU, DOWN, INJECT = range(4, 8)
DOWN_TILES = 8  # On the checkpoint a DOWN item streams as many weight bytes as a GU item.


class TmaMlpKernel(TmaBlockKernel):
    body_names = mlp_half.MlpRows.body_names
    fake_body = mlp_half.MlpRows.fake_body_args

    def __init__(
        self, tokens, hidden, rank, width, experts, k, eps, stages, fp8, stream_fp8=False
    ):
        if stream_fp8 and not fp8:
            raise ValueError("stream_fp8 needs E4M3 routed weights")
        self.fp8, self.stream_fp8 = fp8, stream_fp8
        # All MLP rows are independent, even within a single verified history.
        super().__init__(tokens, hidden, rank, eps, stages, aux_width=width, sequences=tokens)
        if not 1 <= k <= experts <= 256 or k + 1 > 32:
            raise ValueError(
                "TMA block MLP needs top-k over at most 256 experts and one warp lane per "
                "pick including the shared expert"
            )
        if width < TILE_K or width % TILE_K or 2 * experts * width * hidden >= 2**31:
            raise ValueError(
                "TMA block MLP needs expert width tiled by 256 and int32 expert offsets"
            )
        self.experts, self.k, self.width = experts, k, width
        self.slots = min(experts, tokens * k) + 1  # slot zero is shared
        self.nrouter = (experts + ROWS - 1) // ROWS
        self.nbody_flags = 1  # INJECT's routing metadata
        self.union_ready = NamedBarrier(threads=COMPUTE_THREADS + 32)
        self.smem_plan.buffer("picks", Int32, align=16)
        self.smem_plan.buffer("experts", Int32, align=16)
        if stream_fp8:
            self.smem_plan.buffer("qx", Int32, align=16)
            self.smem_plan.buffer("sx", Float32, align=16)

    def body_layouts(self):
        layouts = {
            "picks": cute.make_layout(self.tokens * self.k),
            "experts": cute.make_layout(self.slots),
        }
        if self.stream_fp8:
            n = max(self.hidden, self.width)
            layouts["qx"] = cute.make_layout((self.tokens, n // 4), stride=(n // 4 + 4, 1))
            layouts["sx"] = cute.make_ordered_layout((self.tokens, n // FP8_BLOCK), order=(1, 0))
        return layouts

    def get_name(self):
        name = f"qwen4_tma_mlp_t{self.tokens}_h{self.hidden}_e{self.experts}_{self.k}_s{self.w.n}"
        return name + mlp_half.fp8_suffix(self)

    def body_rows(self):
        # The round-robin deal preserves this order per CTA. W8A8 shares one code/scale
        # buffer: all mixed-input GU reads must finish before DOWN stores SwiGLU codes.
        i, h = self.width, self.hidden
        return (
            [[ROUTER, row, 0] for row in range(self.nrouter)]
            + [[GU, tile, u] for u in range(self.slots) for tile in range(i // ROWS)]
            + [
                [DOWN, tile, u]
                for u in range(self.slots)
                for tile in range(h // (ROWS * DOWN_TILES))
            ]
            + [
                [INJECT, tile, t]
                for t in range(self.tokens)
                for tile in range(h // COMPUTE_THREADS)
            ]
        )

    @cute.jit
    def wide_union(self, p, owner, picks, experts, lane):
        """Warp 0 compacts one 32-expert mask at a time, in ascending ID order."""
        pairs = self.tokens * self.k
        # Repeating a real pick in the tail cannot change the union.
        ids = [picks[cutlass.min(i + lane, pairs - 1)] for i in range(0, pairs, 32)]
        count = Int32(0)
        for tile in cutlass.range_constexpr(self.nrouter):
            mask = Int32(0)
            for e in ids:
                mask |= cutlass.select_(e // 32 == tile, Int32(1) << (e % 32), Int32(0))
            mask = cute.arch.warp_redux_sync(mask, "or")
            slot = count + Int32(cute.arch.popc(mask & cute.arch.lanemask_lt())) + 1
            if ((mask >> lane) & 1) != 0:
                experts[slot] = tile * 32 + lane
            if owner:
                for j in cutlass.range_constexpr(len(ids)):
                    i = j * 32 + lane
                    u = cute.arch.shuffle_sync(slot, ids[j] % 32)
                    if (i < pairs) & (ids[j] // 32 == tile):
                        p.slots[i // self.k, i % self.k] = u
            count += Int32(cute.arch.popc(mask))
        if lane == 0:
            experts[0] = count

    @cute.jit
    def route(self, p, owner, me):
        """Build the CTA's local union. Only the owner writes the global routing results."""
        picks, experts = self.buffer("picks"), self.buffer("experts")
        if me.warp < self.tokens:
            n = cute.ceil_div(self.experts, 32)
            scores = cute.make_rmem_tensor((n,), Float32)
            segments = [
                (
                    p.route_scores,
                    me.warp * self.experts + cutlass.min(32 * j + me.lane, self.experts - 1),
                    1,
                )
                for j in range(n)
            ]
            fetch(segments, scores, p.epoch, uniform=True, backoff=BACKOFF_NS)
            top = -Float32.inf
            for j in cutlass.range_constexpr(n):
                scores[j] = cutlass.select_(
                    32 * j + me.lane < self.experts, scores[j], -Float32.inf
                )
                top = cutlass.max(top, scores[j])
            s, e, prob, kept = route_slot(scores, top, self.experts, self.k, me.lane)
            if me.lane < self.k:
                picks[me.warp * self.k + s] = e
                if owner:
                    p.ids[me.warp, s] = e
                    p.weights[me.warp, s] = BFloat16(prob / kept)
        # Use spare warps for shared gates when possible; otherwise each router does both.
        start = self.tokens if 2 * self.tokens <= COMPUTE_WARPS else 0
        if owner & (me.warp >= start) & (me.warp < start + self.tokens):
            t = me.warp - start
            gate = shared_gate_weight(p.x[t, None], p.w_shared_scalar, self.hidden, me.lane)
            if me.lane == 0:
                p.weights[t, self.k] = gate
        self.sync.sync()
        if cutlass.const_expr(self.tokens * self.k > geometry.MAX_ROUTED_PAIRS):
            if me.warp == 0:
                self.wide_union(p, owner, picks, experts, me.lane)
        elif me.warp == 0:
            valid = me.lane < self.tokens * self.k
            t, s = me.lane // self.k, me.lane % self.k
            e = Int32(-1)
            if valid:
                e = picks[me.lane]
            peers = cute.arch.match_sync(0xFFFFFFFF, e)
            leaders = cute.arch.vote_ballot_sync(valid & ((peers & cute.arch.lanemask_lt()) == 0))
            u = Int32(cute.arch.popc(leaders & ((peers & -peers) - 1))) + 1
            if valid:
                if owner:
                    p.slots[t, s] = u
                if (peers & cute.arch.lanemask_lt()) == 0:
                    experts[u] = e
            if me.lane == 0:
                experts[0] = Int32(cute.arch.popc(leaders))
        self.union_ready.sync()
        if owner & (me.tid == 0):
            cute.arch.store(p.flags.iterator + self.fbody, p.epoch, sem="release", scope="gpu")

    @cute.jit
    def load_routed(self, w, p, matrix: cutlass.Constexpr, row, columns: cutlass.Constexpr):
        stage_k = STAGE_K if self.stream_fp8 else TILE_K
        return load_boxes(
            w,
            p.atoms[matrix],
            p.tiles[matrix],
            row,
            0,
            cute.ceil_div(columns, stage_k),
            "WS",
            pad_k=columns % stage_k != 0,
        )

    @cute.jit
    def load_body(self, p, w, op, tile, u, count, me):
        if op == ROUTER:
            w = load_boxes(w, p.atoms[2], p.tiles[2], tile, 0, self.hidden // TILE_K, "WS")
        elif (op == GU) | (op == DOWN):
            if (u > 0) & (count < 0):
                self.union_ready.sync()
                count = self.buffer("experts")[0]
            if (u == 0) | ((u <= count) & (self.stream_fp8 or not self.fp8)):
                e = Int32(0)
                if u > 0:
                    e = self.buffer("experts")[u]
                if op == GU:
                    if u == 0:
                        w = load_boxes(
                            w, p.atoms[-3], p.tiles[-3], tile, 0, self.hidden // TILE_K, "WS"
                        )
                        w = load_boxes(
                            w, p.atoms[-2], p.tiles[-2], tile, 0, self.hidden // TILE_K, "WS"
                        )
                    else:
                        tile0 = e * (2 * self.width // ROWS) + tile
                        w = self.load_routed(w, p, 3, tile0, self.hidden)
                        w = self.load_routed(w, p, 3, tile0 + self.width // ROWS, self.hidden)
                else:
                    for j in cutlass.range_constexpr(DOWN_TILES):
                        row = tile * DOWN_TILES + j
                        if u == 0:
                            w = load_boxes(
                                w, p.atoms[-1], p.tiles[-1], row, 0, self.width // TILE_K, "WS"
                            )
                        else:
                            w = self.load_routed(
                                w, p, 4, e * (self.hidden // ROWS) + row, self.width
                            )
        return w, count

    @cute.jit
    def fetch_activation(self, p, u, me):
        vectors = self.width // 8
        for j in cutlass.range_constexpr(cute.ceil_div(self.tokens * vectors, COMPUTE_THREADS)):
            vec = me.tid + j * COMPUTE_THREADS
            if vec < self.tokens * vectors:  # whole warps: width is tiled by 256
                values = cute.make_rmem_tensor(8, Float32)
                fetch(
                    [(p.act, u * self.tokens * self.width + vec * 8, 8)],
                    values,
                    p.epoch,
                    uniform=True,
                    backoff=BACKOFF_NS,
                )
                dest = cute.local_tile(p.a[vec // vectors, None], (8,), (vec % vectors,))
                if cutlass.const_expr(self.stream_fp8):
                    if u > 0:
                        store_fp8_chunk(self.buffer("qx"), self.buffer("sx"), vec // vectors,
                                        vec % vectors * 8, values, me.lane)  # fmt: skip
                    else:
                        dest.store(values.load().to(BFloat16))
                else:
                    dest.store(values.load().to(BFloat16))
        self.sync.sync()

    @cute.jit
    def quantize_mixed(self, p, me):
        # Each CTA receives all its GU items before its DOWN items: DOWN can reuse qx and sx.
        vectors = self.hidden // 8
        for j in cutlass.range_constexpr(cute.ceil_div(self.tokens * vectors, COMPUTE_THREADS)):
            vec = me.tid + j * COMPUTE_THREADS
            if vec < self.tokens * vectors:
                t, col = vec // vectors, vec % vectors * 8
                values = load_vec(p.x[t, None], col, 8)
                store_fp8_chunk(self.buffer("qx"), self.buffer("sx"), t, col, values, me.lane)
        self.sync.sync()

    @cute.jit
    def inject_terms(self, p, token, tile, me):
        self.wait(p, self.fbody, 1, me)
        self.wait(p, self.fscale, STREAMS, me)
        # Lane s holds the address and weight of slot s; lane k holds the shared expert.
        s = cutlass.min(me.lane, self.k)
        slot = Int32(0)
        if s < self.k:
            slot = p.slots[token, s]
        weight = Float32(p.weights[token, s])
        col = tile * COMPUTE_THREADS + me.tid
        segments = [
            (
                p.terms,
                (cute.arch.shuffle_sync(slot, s) * self.tokens + token) * self.hidden + col,
                1,
            )
            for s in range(self.k + 1)
        ]
        terms = cute.make_rmem_tensor(self.k + 1, Float32)
        fetch(segments, terms, p.epoch, uniform=True, backoff=BACKOFF_NS)
        total = Float32(0)
        for s in cutlass.range_constexpr(self.k + 1):
            term = bf16_round(terms[s] * cute.arch.shuffle_sync(weight, s))
            if cutlass.const_expr(self.stream_fp8 and s < self.k):
                total += term
                if cutlass.const_expr(s == self.k - 1):
                    total = bf16_round(total)
            else:
                total = bf16_round(total + term)
        self.inject(p, token, col, total)

    @cute.jit
    def expert_tile(self, p, w, x, u, tile, me, gate_up: cutlass.Constexpr):
        """Streamed W8A8 tiles multiply the quantized inputs in qx and sx. The direct W8A16
        schedule uses gemv_bf16's exact lane and MMA order."""
        tiles = (self.hidden if gate_up else self.width) // TILE_K
        if cutlass.const_expr(self.stream_fp8):
            value = Float32(0)
            if u > 0:
                expert = self.buffer("experts")[u]
                scales = p.gate_up_scale if gate_up else p.down_scale
                value, w = multiply_fp8(
                    w, self.buffer("qx"), self.buffer("sx"),
                    scales[expert, tile * ROWS // FP8_BLOCK, None],
                    tiles * TILE_K, p.db, self.sync, me,
                )  # fmt: skip
            else:
                value, w = self.multiply(p, w, x, tiles, me)
        elif cutlass.const_expr(self.fp8):
            value = Float32(0)
            if u > 0:
                if cutlass.const_expr(gate_up):
                    weights, scales = p.w_gate_up, p.gate_up_scale
                else:
                    weights, scales = p.w_down, p.down_scale
                expert = self.buffer("experts")[u]
                xrow = cutlass.min(me.lane // 4, self.tokens - 1)
                rows = tile_rows(me.warp, me.lane)
                acc = [Float32(0)] * 4
                for kt in cutlass.range(tiles, unroll_full=True):
                    for unit in lane_units(me.warp // 2, me.lane):
                        col = kt * TILE_K + unit * 8
                        scale = scales[expert, tile * ROWS // FP8_BLOCK, col // FP8_BLOCK]
                        a = []
                        for r in rows:
                            raw = load_frag(weights[expert, tile * ROWS + r, None], col, 8)
                            frag = cute.make_rmem_tensor((8,), BFloat16)
                            frag.store((raw.load().to(Float32) * scale).to(BFloat16))
                            a.append(cute.recast_tensor(frag, Int32))
                        acc = mma_unit(acc, a[0], a[1], load_words16(x[xrow, None], col))
                value = finish(acc, p.db, self.sync, me.warp, me.lane, me.tid)
            else:
                value, w = self.multiply(p, w, x, tiles, me)
        else:
            value, w = self.multiply(p, w, x, tiles, me)
        return value, w

    @cute.jit
    def compute_body(self, p, w, op, tile, u, count, me):
        row, t = me.tid // MMA_N, me.tid % MMA_N
        if op == ROUTER:
            v, w = self.multiply(p, w, p.x, self.hidden // TILE_K, me)
            idx = tile * ROWS + row
            if (t < self.tokens) & (idx < self.experts):
                publish(p.route_scores, t * self.experts + idx, BFloat16(v), p.epoch)
        elif (op == GU) | (op == DOWN):
            if (u > 0) & (count < 0):
                self.route(p, (op == GU) & (u == 1) & (tile == 0), me)
                count = self.buffer("experts")[0]
                if cutlass.const_expr(self.stream_fp8):  # noqa: SIM102 -- W8A8-only buffers
                    if op == GU:
                        self.quantize_mixed(p, me)
            if (u == 0) | (u <= count):
                if op == GU:
                    g, w = self.expert_tile(p, w, p.x, u, tile, me, True)
                    v, w = self.expert_tile(p, w, p.x, u, tile + self.width // ROWS, me, True)
                    if t < self.tokens:
                        col = (u * self.tokens + t) * self.width + tile * ROWS + row
                        publish(p.act, col, swiglu(g, v), p.epoch)
                else:
                    self.fetch_activation(p, u, me)
                    for j in cutlass.range_constexpr(DOWN_TILES):
                        v, w = self.expert_tile(p, w, p.a, u, tile * DOWN_TILES + j, me, False)
                        if t < self.tokens:
                            col = (
                                (u * self.tokens + t) * self.hidden
                                + (tile * DOWN_TILES + j) * ROWS
                                + row
                            )
                            publish(p.terms, col, BFloat16(v), p.epoch)
        elif op == INJECT:
            self.inject_terms(p, u, tile, me)
        return w, count

    def body_matrices(self, body):
        router, gu, down, sg, su, sd, _scalar = body[:7]
        if self.fp8 and not self.stream_fp8:
            return router, sg, su, sd
        gu = cute.make_tensor(
            gu.iterator,
            cute.make_layout(
                (self.experts * 2 * self.width, self.hidden), stride=(self.hidden, 1)
            ),
        )
        down = cute.make_tensor(
            down.iterator,
            cute.make_layout((self.experts * self.hidden, self.width), stride=(self.width, 1)),
        )
        if self.stream_fp8:
            # TMA moves pairs of E4M3 codes as BF16 cells, preserving the ring's swizzle
            # and fixed 16 KiB transaction. Only the consumer interprets the codes.
            gu = cute.recast_tensor(gu, BFloat16)
            down = cute.recast_tensor(down, BFloat16)
        return router, gu, down, sg, su, sd

    @property
    def body_workspace(self):
        t, h, i, k, e, u = self.tokens, self.hidden, self.width, self.k, self.experts, self.slots
        return {
            "ids": (Int32, (t, k)),
            "weights": (BFloat16, (t, k + 1)),
            "slots": (Int32, (t, k)),
            "act": (Int64, (u, t, i)),
            "terms": (Int64, (u, t, h)),
            "route_scores": (Int64, (t, e)),
        }


class BlockMlpHalf(TmaBlockHalf):
    def __init__(
        self,
        config,
        tokens: int,
        *,
        device: torch.device,
        checked=False,
        leased=False,
        fp8=False,
    ):
        if (
            config.hc_count != 4
            or config.moe_intermediate_size != config.shared_intermediate_size
            or not config.norm_topk_prob
        ):
            raise ValueError(
                "TMA block MLP needs four HC streams, equal SwiGLU widths and renormalized routing"
            )
        pairs = tokens * config.experts_per_token
        fixed = input_bytes(tokens, config.hidden_size, config.moe_intermediate_size)
        fixed += 4 * (pairs + min(config.num_experts, pairs) + 1)
        stream_fp8 = fp8 and geometry.streams_fp8(device)
        if stream_fp8:  # qx (padded rows of codes) and sx
            n = max(config.hidden_size, config.moe_intermediate_size)
            fixed += 4 * tokens * (n // 4 + 4 + n // FP8_BLOCK)
        op = TmaMlpKernel.get_or_build(
            tokens,
            config.hidden_size,
            config.hc_lowrank,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            config.rms_eps,
            block_stages(device, fixed),
            fp8,
            stream_fp8,
            checked=checked,
            **STRICT_CHECKS,
        )
        super().__init__(op, device=device, leased=leased)

    @property
    def expert_ids(self):
        return self.buffers["ids"]

    def __call__(self, hc, moe, h, h_out, *, generation_slot=None):
        self.run(
            hc,
            mlp_half.body_args(moe, self.op.fp8),
            h,
            h_out,
            generation_slot=generation_slot,
        )
