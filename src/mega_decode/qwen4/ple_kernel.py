"""One-token PLE: n-gram row gather → two BF16 GEMVs → gated dilated-conv residual.

One warp gathers one embedding head; the table stays in place even at checkpoint size.
One CTA per hyper-connection stream owns its gate, conv-ring row slice and residual. Its
three reductions use separate SMEM slots, each published once at a compute-role barrier.
There are no intra-launch dependencies between CTAs; scratch is private to each ``Ple``.
"""

import math
from types import SimpleNamespace

import cutlass
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, cute

from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.regmath import (
    bf16_round,
    cta_sum,
    fp32_reciprocal,
    red_layout,
)
from mega_decode.qwen4.hc import STREAMS
from mega_decode.qwen4.head_kernel import RowGemv

HEADS_PER_NGRAM, HEAD_WIDTH = 8, 128
NGRAM_HEADS = 2 * HEADS_PER_NGRAM
EMBED_WIDTH = NGRAM_HEADS * HEAD_WIDTH
HIDDEN = 2048
TAPS, DILATION = 4, 3


class NgramGather(WarpSpecialized):
    def __init__(self, eos: int, fp8: bool = False):
        self.eos = eos
        self.fp8 = fp8
        self.work = WorkStream()

    @role(warps=0, raw=True)
    @cute.jit
    def gather(self, p, me: Local):
        _, (head, _, _) = self.work.single_item()
        table, scale, multipliers, sizes, offsets, tokens, position, ids, embed = p.tensors
        pos = position[0]
        # A current EOS is itself hashed with its history. Only intervening EOS blocks a token.
        previous = Int64(self.eos)
        if pos > 0:
            previous = tokens[pos - 1]
        mixed = (tokens[pos] * multipliers[0]) ^ (previous * multipliers[1])
        if head >= HEADS_PER_NGRAM:
            earlier = Int64(self.eos)
            if (pos >= 2) & (previous != self.eos):
                earlier = tokens[pos - 2]
            mixed = mixed ^ (earlier * multipliers[2])
        size = sizes[head]
        rem = mixed % size
        row = offsets[head] + cutlass.select_(rem < 0, rem + size, rem)
        if me.lane == 0:
            ids[head] = row
        for i in cutlass.range_constexpr(HEAD_WIDTH // 32):
            col = me.lane + 32 * i
            # row is Int64 *before* CuTe multiplies it by the 128-element row stride.
            value = table[row, col]
            if cutlass.const_expr(self.fp8):
                # E4M3 is exact in BF16; round only the scaled product before the GEMVs.
                value = (value.to(Float32) * scale[0].to(Float32)).to(BFloat16)
            embed[head * HEAD_WIDTH + col] = value

    @cute.kernel
    def kernel(self, tensors, bound):
        self.begin_roles(work=bound)
        self.run_roles(SimpleNamespace(tensors=tensors))

    @cute.jit
    def __call__(
        self,
        table: cute.Tensor,
        scale: cute.Tensor | None,
        multipliers: cute.Tensor,
        sizes: cute.Tensor,
        offsets: cute.Tensor,
        tokens: cute.Tensor,
        pos: cute.Tensor,
        ids: cute.Tensor,
        embed: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((NGRAM_HEADS, 1, 1))
        self.kernel.set_name_prefix("qwen4_ngram_gather")
        tensors = (table, scale, multipliers, sizes, offsets, tokens, pos, ids, embed)
        self.kernel(tensors, bound).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_gather(op: NgramGather, gpu_arch: str):
    fake = make_fake_compact_tensor
    return compile_tvm_ffi(
        op,
        fake(
            Float8E4M3FN if op.fp8 else BFloat16,
            (cute.sym_int64(), HEAD_WIDTH),
            assumed_align=1 if op.fp8 else 2,
        ),
        fake(BFloat16, (1,), assumed_align=2) if op.fp8 else None,
        fake(Int64, (3,), assumed_align=8),
        fake(Int64, (NGRAM_HEADS,), assumed_align=8),
        fake(Int64, (NGRAM_HEADS,), assumed_align=8),
        fake(Int64, (cute.sym_int(),), assumed_align=8),
        fake(Int32, (1,), assumed_align=4),
        fake(Int64, (NGRAM_HEADS,), assumed_align=8),
        fake(BFloat16, (EMBED_WIDTH,), assumed_align=2),
        name="qwen4_ngram_gather",
        gpu_arch=gpu_arch,
    )


@cute.jit
def signed_gate(dot):
    # HF rounds its reduction, scaling, clamp, sqrt and sigmoid in BF16.
    score = bf16_round(bf16_round(dot) * fp32_reciprocal(math.sqrt(HIDDEN)))
    mag = bf16_round(cute.math.sqrt(cutlass.max(cute.math.abs(score), bf16_round(Float32(1e-6)))))
    signed = cutlass.select_(score < 0, -mag, cutlass.select_(score > 0, mag, Float32(0)))
    return bf16_round(1.0 / (1.0 + cute.math.exp(-signed)))


class PleResidual(WarpSpecialized):
    def __init__(self, eps: float):
        self.eps = eps
        self.work = WorkStream()
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("red", Float32)

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def residual(self, p, me: Local):
        _, (stream, _, _) = self.work.single_item()
        key, value, h, wk, wq, wc, conv, ring, pos, out = p.tensors
        red = p.red
        base = stream * HIDDEN + me.tid
        n = HIDDEN // COMPUTE_THREADS
        ks, qs = Float32(0), Float32(0)
        for i in cutlass.range_constexpr(n):
            idx = base + i * COMPUTE_THREADS
            k, q = key[idx].to(Float32), h[idx].to(Float32)
            ks += k * k
            qs += q * q
        ks, qs = cta_sum(red, self.csync, (ks, qs), 0, me.warp, me.lane)
        ki = cute.math.rsqrt(ks / HIDDEN + self.eps)
        qi = cute.math.rsqrt(qs / HIDDEN + self.eps)
        dot = Float32(0)
        for i in cutlass.range_constexpr(n):
            idx = base + i * COMPUTE_THREADS
            k = bf16_round(key[idx].to(Float32) * ki * (1.0 + wk[idx].to(Float32)))
            q = bf16_round(h[idx].to(Float32) * qi * (1.0 + wq[idx].to(Float32)))
            dot += bf16_round(k * q)
        gate = signed_gate(cta_sum(red, self.csync, (dot,), 1, me.warp, me.lane)[0])
        gated = cute.make_rmem_tensor((n,), Float32)
        total = Float32(0)
        for i in cutlass.range_constexpr(n):
            g = bf16_round(gate * value[me.tid + i * COMPUTE_THREADS].to(Float32))
            gated[i] = g
            total += g * g
        total = cta_sum(red, self.csync, (total,), 2, me.warp, me.lane)[0]
        inv = cute.math.rsqrt(total / HIDDEN + self.eps)
        t = pos[0]
        for i in cutlass.range_constexpr(n):
            idx = base + i * COMPUTE_THREADS
            normed = bf16_round(gated[i] * inv * (1.0 + wc[idx].to(Float32)))
            ring[t % ring.shape[0], idx] = normed.to(BFloat16)
            acc = Float32(0)
            for tap in cutlass.range_constexpr(TAPS - 1):
                earlier = t - (TAPS - 1 - tap) * DILATION
                if earlier >= 0:
                    acc += ring[earlier % ring.shape[0], idx].to(Float32) * conv[idx, tap].to(
                        Float32
                    )
            acc = bf16_round(acc + normed * conv[idx, TAPS - 1].to(Float32))
            silu = bf16_round(acc / (1.0 + cute.math.exp(-acc)))
            out[idx] = (h[idx].to(Float32) + bf16_round(gated[i] + silu)).to(BFloat16)

    @cute.kernel
    def kernel(self, tensors, bound):
        self.begin_roles(work=bound, layouts={"red": red_layout(3)})
        self.run_roles(SimpleNamespace(tensors=tensors, red=self.buffer("red")))

    @cute.jit
    def __call__(
        self,
        key: cute.Tensor,
        value: cute.Tensor,
        h: cute.Tensor,
        wk: cute.Tensor,
        wq: cute.Tensor,
        wc: cute.Tensor,
        conv: cute.Tensor,
        ring: cute.Tensor,
        pos: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((STREAMS, 1, 1))
        self.kernel.set_name_prefix("qwen4_ple_residual")
        self.kernel((key, value, h, wk, wq, wc, conv, ring, pos, out), bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_residual(op: PleResidual, gpu_arch: str):
    hc = STREAMS * HIDDEN

    def bf16(*shape):
        return make_fake_compact_tensor(BFloat16, shape, assumed_align=2)

    return compile_tvm_ffi(
        op,
        bf16(hc),
        bf16(HIDDEN),
        bf16(hc),
        bf16(hc),
        bf16(hc),
        bf16(hc),
        bf16(hc, TAPS),
        bf16(cute.sym_int(), hc),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
        bf16(hc),
        name="qwen4_ple_residual",
        gpu_arch=gpu_arch,
    )


class Ple:
    """Hash, project and gate a single token, updating the supplied PLE ring in place.

    ``tokens[pos]`` must already contain the current token. The compact BF16 ring has shape
    ``(CONV_RING, hc_size)`` and no other reader or writer uses this stage's scratch in flight.
    """

    def __init__(self, config, *, device: torch.device, checked: bool = False, fp8: bool = False):
        if (config.ngram_size, config.heads_per_ngram, config.ple_embed_dim) != (
            3,
            HEADS_PER_NGRAM,
            EMBED_WIDTH,
        ) or (config.hidden_size, config.hc_count, config.ple_conv) != (HIDDEN, STREAMS, TAPS):
            raise ValueError(
                "PLE requires 16 × 128 embedding heads, four 2048-wide streams and four taps"
            )
        self.gpu_arch = hardware(device).gpu_arch
        self.gather = NgramGather.get_or_build(config.eos_token_id, fp8=fp8, checked=checked)
        self.rows = RowGemv(EMBED_WIDTH, device=device, checked=checked)
        self.residual = PleResidual.get_or_build(
            config.rms_eps, checked=checked, alias_check="strict"
        )
        self.ids = torch.empty(NGRAM_HEADS, device=device, dtype=torch.int64)
        self.embed = torch.empty(EMBED_WIDTH, device=device, dtype=torch.bfloat16)
        self.key = torch.empty(STREAMS * HIDDEN, device=device, dtype=torch.bfloat16)
        self.value = torch.empty(HIDDEN, device=device, dtype=torch.bfloat16)

    def kernels(self) -> list[tuple]:
        return [
            (compile_gather, self.gather, self.gpu_arch),
            *self.rows.kernels(),
            (compile_residual, self.residual, self.gpu_arch),
        ]

    def __call__(self, w, h, tokens, ple_ring, pos, h_out) -> None:
        compile_gather(self.gather, self.gpu_arch)(
            w.table,
            w.table_scale.view(1) if w.table_scale is not None else None,
            w.multipliers,
            w.vocab_sizes,
            w.offsets,
            tokens,
            pos,
            self.ids,
            self.embed,
        )
        self.rows(w.key, self.embed, self.key)
        self.rows(w.value, self.embed, self.value)
        compile_residual(self.residual, self.gpu_arch)(
            self.key,
            self.value,
            h,
            w.norm_key,
            w.norm_query,
            w.norm_conv,
            w.conv,
            ple_ring,
            pos,
            h_out,
        )
