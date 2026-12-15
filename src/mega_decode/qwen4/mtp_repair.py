"""Repair Qwen4's MTP cache from a verified block, without running the MTP decoder.

Five small-M matrix products use cuBLAS. Stream-ordered Triton epilogues retain the eager
bf16 rounding points, gather successors from the target's token cache, and update the MTP
feature ring, KV heads and index. Only K, V and the indexer's key rows are projected: the
hyper-connection injection weights, queries, attention output and MoE are not needed.
"""

import torch
import triton
import triton.language as tl

from mega_decode.qwen4 import geometry, mtp, ref


@triton.jit
def _norm(x, weight, EPS: tl.constexpr, N: tl.constexpr):
    x = x.to(tl.float32)
    return x * tl.rsqrt(tl.sum(x * x, 0) / N + EPS) * (1.0 + weight.to(tl.float32))


@triton.jit(do_not_specialize=["row_stride", "col_stride", "pos_stride"])
def _prepare(
    Features,
    Positions,
    History,
    Embed,
    Ring,
    HWeight,
    EWeight,
    HOut,
    EOut,
    row_stride,
    col_stride,
    pos_stride,
    H: tl.constexpr,
    HC: tl.constexpr,
    RING: tl.constexpr,
    EPS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + t * pos_stride).to(tl.int64)
    if tl.program_id(1) == 0:
        i = tl.arange(0, HC)
        source = Features + i.to(tl.int64) * col_stride
        if t == 0:
            x = tl.load(Ring + ((pos + RING - 1) % RING) * HC + i)
        else:
            x = tl.load(source + (t - 1) * row_stride)
        tl.store(HOut + t * HC + i, _norm(x, tl.load(HWeight + i), EPS, HC))
        # T < RING: no writer touches this block's predecessor, even at ring wrap.
        tl.store(Ring + (pos % RING) * HC + i, tl.load(source + t * row_stride))
    else:
        j = tl.arange(0, H)
        token = tl.load(History + pos).to(tl.int64)
        embed = tl.load(Embed + token * H + j)
        tl.store(EOut + t * H + j, _norm(embed, tl.load(EWeight + j), EPS, H))


@triton.jit
def _fuse_norm(
    Streams, Embedding, Weight, Out, H: tl.constexpr, N: tl.constexpr, EPS: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, H)
    row = (t * N + s) * H + i
    x = (tl.load(Streams + row).to(tl.float32) + tl.load(Embedding + t * H + i)).to(tl.bfloat16)
    tl.store(Out + row, _norm(x, tl.load(Weight + s * H + i), EPS, H))


@triton.jit
def _silu(Low, N: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    p = Low + tl.program_id(0).to(tl.int64) * R + i
    x = (tl.load(p, i < R, 0).to(tl.float32) / N).to(tl.bfloat16).to(tl.float32)
    tl.store(p, x * tl.sigmoid(x), i < R)


@triton.jit
def _mix(Up, Normed, Mixed, H: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = t * (N * H) + tl.arange(0, N)[:, None] * H + i[None, :]
    gate = tl.sigmoid(tl.load(Up + row).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    gated = (gate * tl.load(Normed + row)).to(tl.bfloat16).to(tl.float32)
    tl.store(Mixed + t * H + i, tl.sum(gated, 0) / N)


@triton.jit
def _norm_rope(x, Norm, Freq, pos, D: tl.constexpr, ROT: tl.constexpr, EPS: tl.constexpr):
    i = tl.arange(0, D)
    y = _norm(x, tl.load(Norm + i), EPS, D).to(tl.bfloat16).to(tl.float32)
    other = tl.gather(y, i ^ (ROT // 2), 0)
    angle = pos.to(tl.float32) * tl.load(Freq + i % (ROT // 2))
    cosine = tl.cos(angle).to(tl.bfloat16).to(tl.float32)
    sine = tl.sin(angle).to(tl.bfloat16).to(tl.float32)
    a = (y * cosine).to(tl.bfloat16).to(tl.float32)
    b = (other * sine).to(tl.bfloat16).to(tl.float32)
    return tl.where(i < ROT, tl.where(i < ROT // 2, a - b, a + b), y)


@triton.jit(do_not_specialize=["length", "tokens"])
def _write_cache(
    Proj,
    Positions,
    KNorm,
    INorm,
    Freq,
    K,
    V,
    Raw,
    Pool,
    length,
    tokens,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    IDX: tl.constexpr,
    ROT: tl.constexpr,
    GROUP: tl.constexpr,
    EPS: tl.constexpr,
):
    job = tl.program_id(0).to(tl.int64)
    width: tl.constexpr = 2 * HEADS * D + IDX
    # At target position zero the dummy predecessor is written to the last cache slot.
    pos0 = tl.load(Positions).to(tl.int64)
    first = tl.where(pos0 == 0, length - 1, pos0 - 1)
    if job < tokens * HEADS:
        t, head = job // HEADS, job % HEADS
        pos = (first + t) % length
        p = Proj + t * width + head * D + tl.arange(0, D)
        dest = (head * length + pos) * D + tl.arange(0, D)
        tl.store(K + dest, _norm_rope(tl.load(p), KNorm, Freq, pos, D, ROT, EPS))
        tl.store(V + dest, tl.load(p + HEADS * D))
    else:
        # One CTA owns both the raw keys and pooled result for an entire touched group.
        # Overlay this block's projected rows in registers: no cross-CTA read-after-write.
        g = (first // GROUP + job - tokens * HEADS) % (length // GROUP)
        slots = g * GROUP + tl.arange(0, GROUP)
        i = tl.arange(0, IDX)
        row = (slots + length - first) % length
        active = row[:, None] < tokens
        target = Raw + slots[:, None] * IDX + i[None, :]
        new = tl.load(Proj + row[:, None] * width + 2 * HEADS * D + i[None, :], active, 0)
        old = tl.load(target, ~active, 0)
        tl.store(target, new, active)
        pooled = (tl.sum(tl.where(active, new, old).to(tl.float32), 0) / GROUP).to(tl.bfloat16)
        tl.store(Pool + g * IDX + i, _norm_rope(pooled, INorm, Freq, g * GROUP, IDX, ROT, EPS))


class MTPRepair:
    """Stream-ordered scratch for a verify block on an MTPMegakernel's immutable weights."""

    def __init__(self, context: mtp.MTPDrafter):
        self.context = context
        w = context.weights
        c = w.decoder.config
        device = w.decoder.embed.device
        target_tokens = context.target_tokens
        if (
            target_tokens.stride() != (1,)
            or target_tokens.dtype != torch.long
            or target_tokens.device != device
        ):
            raise ValueError("target_tokens must be a contiguous int64 vector on the model device")
        geometry.check_tensor(device, "pre_fc_norm_hidden", w.pre_fc_norm_hidden, (c.hc_size,))
        geometry.check_tensor(
            device, "pre_fc_norm_embedding", w.pre_fc_norm_embedding, (c.hidden_size,)
        )
        a = w.decoder.layers[0].mixer
        self.keys = torch.cat((a.k, a.v, a.index_qk[-c.index_head_dim :])).T
        self.freq = ref.inverse_frequencies(c.rope_theta, c.rotary_dim, device)
        buf = w.decoder.embed.new_empty
        rows = geometry.MAX_VERIFY_TOKENS
        self.h_in, self.h_proj = (buf((rows, c.hc_size)) for _ in range(2))
        self.e_in, self.e_proj = (buf((rows, c.hidden_size)) for _ in range(2))
        self.low = buf((rows, c.hc_lowrank))
        self.proj = buf((rows, self.keys.shape[1]))

    @torch.no_grad()
    def __call__(self, features: torch.Tensor, positions: torch.Tensor) -> None:
        """Commit all consecutive target rows, including rejected rows (overwritten on rewind)."""
        ctx = self.context
        w, cache = ctx.weights, ctx.cache
        c = w.decoder.config
        hc, a = w.decoder.layers[0].attn_hc, w.decoder.layers[0].mixer
        t, h, n = positions.numel(), c.hidden_size, c.hc_count
        geometry.check_verify_tokens(t)
        if positions.shape != (t,) or features.shape != (t, c.hc_size):
            raise ValueError("MTP repair requires one HC row per consecutive position")
        h_in, h_proj, e_in, e_proj, low, proj = (
            x[:t] for x in (self.h_in, self.h_proj, self.e_in, self.e_proj, self.low, self.proj)
        )
        with torch.cuda.device(features.device):
            _prepare[(t, 2)](
                features,
                positions,
                ctx.target_tokens,
                w.decoder.embed,
                ctx.features,
                w.pre_fc_norm_hidden,
                w.pre_fc_norm_embedding,
                h_in,
                e_in,
                *features.stride(),
                positions.stride(0),
                h,
                n * h,
                ctx.features.shape[0],
                c.rms_eps,
            )
            torch.mm(h_in.view(-1, h), w.fc_hidden.T, out=h_proj.view(-1, h))
            torch.mm(e_in, w.fc_embedding.T, out=e_proj)
            _fuse_norm[(t, n)](h_proj, e_proj, hc.norm, h_in, h, n, c.rms_eps)
            torch.mm(h_in, hc.down.T, out=low)
            _silu[(t,)](low, n, c.hc_lowrank, triton.next_power_of_2(c.hc_lowrank))
            torch.mm(low, hc.up.T, out=h_proj)
            _mix[(t, h // 128)](h_proj, h_in, e_in, h, n, 128)
            torch.mm(e_in, self.keys, out=proj)
            # At worst the first token fills the last slot of a group.
            groups = min(cache.max_len // c.index_group, 1 + triton.cdiv(t - 1, c.index_group))
            _write_cache[(t * c.num_kv_heads + groups,)](
                proj,
                positions,
                a.k_norm,
                a.index_k_norm,
                self.freq,
                cache.k,
                cache.v,
                cache.index_k,
                cache.index_groups,
                cache.max_len,
                t,
                c.num_kv_heads,
                c.head_dim,
                c.index_head_dim,
                c.rotary_dim,
                c.index_group,
                c.rms_eps,
            )
