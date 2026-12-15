"""Qwen4 verified block MLP with a warp-specialized TMA weight ring.

A cooperative CTA runs one dependency-ordered instruction list. Warp 8 streams 32 × 256 bf16
weight stages; warps 0–7 multiply them by all tokens using mma.sync. LOW normalizes each
HC stream and MIX produces pairs of tiles. The router publishes logits with their epoch;
before its first routed item each CTA ranks the same logits and shares its compact expert
union with its load warp. The shared expert needs no routing decision.

GU activations and DOWN terms cross CTAs as (bf16-rounded value, epoch) words. Only the
first routed GU item publishes the token-to-slot map and routing weights for INJECT. It
releases their flag after both roles join; INJECT acquires it and visits a token's slots
in ascending expert order, rounding each weighted contribution and addition to bf16.
"""

import cutlass
from attn_gym.warpdrive import NamedBarrier
from cutlass import BFloat16, Float32, Int32, Int64, cute

from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    MMA_N,
    ROWS,
    TILE_K,
)
from mega_decode.megakernel.multi_gemv import finish, lane_units, mma_unit, tile_rows
from mega_decode.megakernel.regmath import bf16_round, load_frag, load_words16
from mega_decode.megakernel.ring import load_boxes
from mega_decode.megakernel.tagged import fetch, publish
from mega_decode.qwen4 import mlp_half
from mega_decode.qwen4.moe_kernel import (
    route_slot,
    shared_gate_weight,
    swiglu,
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

    def __init__(self, tokens, hidden, rank, width, experts, k, eps, stages, fp8):
        self.fp8 = fp8
        super().__init__(tokens, hidden, rank, eps, stages, aux_width=width)
        if (
            width < TILE_K
            or width % TILE_K
            or tokens * k > 32
            or not 1 <= k <= experts <= 256
            or 2 * experts * width * hidden >= 2**31
        ):
            raise ValueError(
                "TMA block MLP needs expert width tiled by 256, at most 32 token/slot pairs and int32 expert offsets"
            )
        self.experts, self.k, self.width = experts, k, width
        self.slots = min(experts, tokens * k) + 1  # slot zero is shared
        self.nrouter = (experts + ROWS - 1) // ROWS
        self.nbody_flags = 1  # INJECT's routing metadata
        self.union_ready = NamedBarrier(threads=COMPUTE_THREADS + 32)
        self.smem_plan.buffer("picks", Int32, align=16)
        self.smem_plan.buffer("experts", Int32, align=16)

    def body_layouts(self):
        return {
            "picks": cute.make_layout(self.tokens * self.k),
            "experts": cute.make_layout(self.slots),
        }

    def get_name(self):
        name = f"qwen4_tma_mlp_t{self.tokens}_h{self.hidden}_e{self.experts}_{self.k}_s{self.w.n}"
        return name + "_fp8" if self.fp8 else name

    def body_rows(self):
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
        if owner & (me.warp >= self.tokens) & (me.warp < 2 * self.tokens):
            t = me.warp - self.tokens
            gate = shared_gate_weight(p.x[t, None], p.w_shared_scalar, self.hidden, me.lane)
            if me.lane == 0:
                p.weights[t, self.k] = gate
        self.sync.sync()
        if me.warp == 0:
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
    def load_body(self, p, w, op, tile, u, count, me):
        if op == ROUTER:
            w = load_boxes(w, p.atoms[2], p.tiles[2], tile, 0, self.hidden // TILE_K, "WS")
        elif (op == GU) | (op == DOWN):
            if (u > 0) & (count < 0):
                self.union_ready.sync()
                count = self.buffer("experts")[0]
            if (u == 0) | ((u <= count) & (not self.fp8)):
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
                        w = load_boxes(
                            w, p.atoms[3], p.tiles[3], tile0, 0, self.hidden // TILE_K, "WS"
                        )
                        w = load_boxes(
                            w,
                            p.atoms[3],
                            p.tiles[3],
                            tile0 + self.width // ROWS,
                            0,
                            self.hidden // TILE_K,
                            "WS",
                        )
                else:
                    for j in cutlass.range_constexpr(DOWN_TILES):
                        row = tile * DOWN_TILES + j
                        if u == 0:
                            w = load_boxes(
                                w, p.atoms[-1], p.tiles[-1], row, 0, self.width // TILE_K, "WS"
                            )
                        else:
                            w = load_boxes(
                                w,
                                p.atoms[4],
                                p.tiles[4],
                                e * (self.hidden // ROWS) + row,
                                0,
                                self.width // TILE_K,
                                "WS",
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
                dest.store(values.load().to(BFloat16))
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
            total = bf16_round(total + bf16_round(terms[s] * cute.arch.shuffle_sync(weight, s)))
        self.inject(p, token, col, total)

    @cute.jit
    def expert_tile(self, p, w, x, u, tile, me, gate_up: cutlass.Constexpr):
        """Routed FP8 weights bypass TMA but use gemv_bf16's exact lane and MMA order."""
        tiles = (self.hidden if gate_up else self.width) // TILE_K
        if cutlass.const_expr(self.fp8):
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
        if self.fp8:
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
        self, config, tokens: int, *, device="cuda", checked=False, leased=False, fp8=False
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
            checked=checked,
            alias_check="strict",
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
