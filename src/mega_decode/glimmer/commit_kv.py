"""Commit one DFlash context block to all assistant layers in one launch.

A CTA projects one K or V head for the whole block. Keeping all 128 channels
local lets K finish RMSNorm and rotate-half without scratch or grid synchronization.
"""

import torch
import triton
import triton.language as tl
from transformers import MuseGlimmerAssistantModel

from mega_decode.megakernel.device import hardware

from . import ref


@triton.jit
def _select(weights, index):
    # Reuse the noise layers' original matrices rather than packing a second copy.
    ptr = weights[0]
    for i in tl.static_range(1, len(weights)):
        ptr = tl.where(index == i, weights[i], ptr)
    return ptr


@triton.jit(do_not_specialize=["tokens", "capacity"])
def _commit_kv(
    Context,
    Positions,
    Projections,
    Norms,
    Freq,
    Keys,
    Values,
    tokens,
    capacity,
    position_stride,
    H: tl.constexpr,
    NKV: tl.constexpr,
    EPS: tl.constexpr,
):
    head, projection = tl.program_id(0), tl.program_id(1)
    layer = projection // 2
    weight = _select(Projections, projection)
    t, d = tl.arange(0, 16), tl.arange(0, 128)
    rows = head * 128 + d
    acc = tl.zeros((128, 16), tl.float32)
    for start in range(0, H, 128):
        cols = start + d
        w = tl.load(weight + rows[:, None] * H + cols[None, :])
        x = tl.load(Context + t[:, None] * H + cols[None, :], t[:, None] < tokens, 0)
        acc = tl.dot(w, tl.trans(x), acc)

    out = acc.to(tl.bfloat16)
    pos = tl.load(Positions + t * position_stride, t < tokens, 0)
    slot = (layer * capacity + pos) * (NKV * 128) + head * 128
    if projection % 2 == 1:
        tl.store(Values + slot[:, None] + d[None, :], tl.trans(out), t[:, None] < tokens)
    else:
        # HF rounds both the projection and the unweighted RMSNorm to BF16.
        k = out.to(tl.float32)
        inv = tl.rsqrt(tl.sum(k * k, 0) / 128 + EPS)
        scale = tl.load(_select(Norms, layer) + d)
        k = (k * inv[None, :]).to(tl.bfloat16) * scale[:, None]
        lo, hi = tl.split(tl.permute(tl.reshape(k, (2, 64, 16)), (2, 1, 0)))
        i = tl.arange(0, 64)
        angle = pos[:, None].to(tl.float32) * tl.load(Freq + i)[None, :]
        c, s = tl.cos(angle).to(tl.bfloat16), tl.sin(angle).to(tl.bfloat16)
        dst = Keys + slot[:, None] + i[None, :]
        tl.store(dst, lo * c - hi * s, t[:, None] < tokens)
        tl.store(dst + 64, hi * c + lo * s, t[:, None] < tokens)


@triton.jit(do_not_specialize=["tokens", "capacity"])
def _commit_kv_batch(
    Context,
    Positions,
    Projections,
    Norms,
    Freq,
    Keys,
    Values,
    tokens,
    capacity,
    position_stride,
    H: tl.constexpr,
    NKV: tl.constexpr,
    EPS: tl.constexpr,
):
    # Local positions drive RoPE. Offset only the storage base and the layer stride.
    slot = tl.program_id(2)
    row = slot * tokens
    base = slot * capacity * (NKV * 128)
    _commit_kv(
        Context + row * H,
        Positions + row * position_stride,
        Projections,
        Norms,
        Freq,
        Keys + base,
        Values + base,
        tokens,
        capacity * tl.num_programs(2),
        position_stride,
        H,
        NKV,
        EPS,
    )


class CommitKV:
    """Project ``tokens`` normalized BF16 context rows per sequence into its draft cache."""

    def __init__(self, model: MuseGlimmerAssistantModel, cache: ref.Cache, tokens: int):
        config = model.config
        self.h, self.nkv = config.hidden_size, config.num_key_value_heads
        self.eps = config.rms_norm_eps
        if not 2 <= tokens <= 16 or tokens > cache.max_len:
            raise ValueError("DFlash commit requires 2..16 rows within cache capacity")
        if config.head_dim != 128 or self.h % 128:
            raise ValueError("DFlash commit requires 128-wide heads and 128-wide tiles")
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError("DFlash commit requires default RoPE")
        self.cache, self.tokens = cache, tokens
        self.sequences = cache.k.shape[1] if cache.k.ndim == 5 else 1
        # Only 80 CTAs for the full assistant: use the spare shared memory to
        # keep six K slices in flight on a B200-class GPU (221,200 bytes per CTA).
        full = (tokens, self.h, self.nkv, config.num_hidden_layers) == (16, 6656, 8, 5)
        self.stages = 6 if hardware(cache.k.device).b200_class and full else 2
        self.freq = model.rotary_emb.inv_freq.float()
        self.projections = tuple(
            projection.weight
            for layer in model.layers
            for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj)
        )
        self.norms = tuple(layer.self_attn.k_norm.weight for layer in model.layers)

    def kernels(self) -> list[tuple]:
        return []  # Triton compiles on warmup, outside Warpdrive's precompile inventory.

    def __call__(self, context: torch.Tensor, positions: torch.Tensor) -> None:
        """Write all rows, including rejected ones, at distinct in-bounds positions."""
        rows = self.sequences * self.tokens
        if (
            context.shape != (rows, self.h)
            or context.dtype != torch.bfloat16
            or not context.is_contiguous()
            or context.device != self.cache.k.device
        ):
            raise ValueError(f"expected contiguous BF16 context [{rows}, {self.h}]")
        if (
            positions.shape != (rows,)
            or positions.dtype != torch.long
            or positions.device != context.device
        ):
            raise ValueError(f"expected device int64 positions [{rows}]")
        kernel = _commit_kv_batch if self.sequences > 1 else _commit_kv
        with torch.cuda.device(context.device):
            kernel[(self.nkv, len(self.projections), self.sequences)](
                context,
                positions,
                self.projections,
                self.norms,
                self.freq,
                self.cache.k,
                self.cache.v,
                self.tokens,
                self.cache.max_len,
                positions.stride(0),
                self.h,
                self.nkv,
                self.eps,
                num_warps=8,
                num_stages=self.stages,
                enable_fp_fusion=False,
            )
