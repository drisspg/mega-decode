"""Muse Glimmer 1.5's DFlash-2 block-diffusion assistant for ``megakernel.spec.SpecStep``.

Direct safetensors loader and CUDA-graph-capturable forward pass for BF16 and
W4A16_NVFP4 ``DFlash2DraftModel`` checkpoints, with causal within-block grouped
dynamic convolutions and the low-rank bilinear candidate selector.
"""

import importlib
import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from mega_decode.megakernel.device import (
    available_hardware,
    can_parallel_h2d,
    load_safetensors_cuda,
)
from mega_decode.megakernel.sampling import Sampling, categorical

from . import modelopt, ref
from .dflash_config import DFlash2Config
from .modelopt import NVFP4

if TYPE_CHECKING:
    from .head_sm100 import VocabHead


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3 / assistant uncentered RMSNorm (rounds normalized activations before weight)."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


_linear = ref.linear  # BF16 or ModelOpt, on any device


def _rotary_angles(
    positions: torch.Tensor, inv_freq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    phase = positions.float()[:, None] * inv_freq
    phase = torch.cat((phase, phase), dim=-1)[:, None]
    return phase.cos().bfloat16(), phase.sin().bfloat16()


def _is_nvfp4_assistant(metadata: dict[str, Any]) -> bool:
    q = metadata.get("quantization_config")
    if q is None:
        return False
    if not isinstance(q, dict):
        raise TypeError("quantization_config must be a JSON object")
    if q.get("kv_cache_quant_algo") or q.get("kv_cache_scheme"):
        raise ValueError("DFlash-2 requires a BF16 KV cache")
    if (
        q.get("quant_method", "modelopt") == "modelopt"
        and q.get("quant_algo") == "W4A16_NVFP4"
        and q.get("group_size") == 16
    ):
        return True
    raise ValueError(f"unsupported DFlash-2 quantization_config: {q}")


def grouped_conv_ref(
    u: torch.Tensor,
    base: torch.Tensor,
    delta: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Reference causal within-block grouped dynamic depthwise conv (FP32 compute, BF16 store)."""
    n, h = u.shape
    if n % block_size or h % group_size:
        raise ValueError(
            f"grouped_conv requires N ({n}) % block_size ({block_size}) == 0 and "
            f"H ({h}) % group_size ({group_size}) == 0"
        )
    m = h // group_size
    b = n // block_size
    u_f = u.float().view(b, block_size, m, group_size)
    base_f = base.float().view(2, m, group_size)
    delta_f = delta.float().reshape(b, block_size, 2, m, 1)
    a0 = base_f[0] + delta_f[:, :, 0]
    a1 = base_f[1] + delta_f[:, :, 1]
    out = a0 * u_f
    out[:, 1:] = out[:, 1:] + a1[:, 1:] * u_f[:, :-1]
    return out.reshape(n, h).to(u.dtype)


@triton.jit
def _grouped_conv(
    U,
    Base,
    Delta,
    Out,
    u_stride_n,
    d_stride_n,
    d_stride_t,
    H: tl.constexpr,
    G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = c < H
    g = c // G
    p = n % BLOCK_SIZE

    u_cur = tl.load(U + n * u_stride_n + c, valid, 0.0).to(tl.float32)
    b0 = tl.load(Base + c, valid, 0.0).to(tl.float32)
    d0 = tl.load(Delta + n * d_stride_n + g, valid, 0.0).to(tl.float32)
    res = (b0 + d0) * u_cur
    if p >= 1:
        u_prev = tl.load(U + (n - 1) * u_stride_n + c, valid, 0.0).to(tl.float32)
        b1 = tl.load(Base + H + c, valid, 0.0).to(tl.float32)
        d1 = tl.load(Delta + n * d_stride_n + d_stride_t + g, valid, 0.0).to(tl.float32)
        res += (b1 + d1) * u_prev
    tl.store(Out + n * H + c, res.to(tl.bfloat16), valid)


def grouped_conv(
    u: torch.Tensor,
    base: torch.Tensor,
    delta: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Causal within-block grouped dynamic depthwise conv (Triton on CUDA, PyTorch on CPU)."""
    n, h = u.shape
    if n % block_size or h % group_size:
        raise ValueError(
            f"grouped_conv requires N ({n}) % block_size ({block_size}) == 0 and "
            f"H ({h}) % group_size ({group_size}) == 0"
        )
    if not u.is_cuda:
        return grouped_conv_ref(u, base, delta, block_size, group_size)
    if u.stride(-1) != 1:
        u = u.contiguous()
    if delta.stride(-1) != 1:
        delta = delta.contiguous()
    base = base.contiguous()
    out = torch.empty_like(u)
    block_c = 256
    with torch.cuda.device(u.device):
        _grouped_conv[(n, triton.cdiv(h, block_c))](
            u,
            base,
            delta,
            out,
            u.stride(0),
            delta.stride(0),
            delta.stride(1),
            h,
            group_size,
            block_size,
            block_c,
            enable_fp_fusion=False,
        )
    return out


@dataclass(frozen=True)
class DFlashGroupedConv:
    """Input/output dynamic grouped depthwise convolution wrapping a sublayer."""

    base_kernel: torch.Tensor  # BF16 [2, 2, H]
    kernel_projection: torch.Tensor  # BF16 [2 * 2 * (H // G), H]
    group_size: int
    block_size: int

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, h = x.shape
        groups = h // self.group_size
        delta = F.linear(x, self.kernel_projection).view(n, 2, 2, groups)
        delta_in = delta[:, 0]
        delta_out = delta[:, 1]
        return grouped_conv(
            x, self.base_kernel[0], delta_in, self.block_size, self.group_size
        ), delta_out

    def finish(self, y: torch.Tensor, delta_out: torch.Tensor) -> torch.Tensor:
        return grouped_conv(y, self.base_kernel[1], delta_out, self.block_size, self.group_size)


@triton.jit(do_not_specialize=["num_drafts"])
def _selector_walk(
    Scores,
    CandIds,
    Noise,
    OutIds,
    OutProbs,
    num_drafts,
    inv_temp,
    K: tl.constexpr,
    BK: tl.constexpr,
    SAMPLING: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BK)
    valid = c < K
    prev = tl.zeros((), dtype=tl.int32)

    for e in range(num_drafts):
        row_base = (b * num_drafts + e) * K * K + prev.to(tl.int64) * K
        s = tl.load(Scores + row_base + c, valid, -float("inf"))
        if SAMPLING:
            scaled = s * inv_temp
            m = tl.max(scaled, axis=0)
            ex = tl.where(valid, tl.exp(scaled - m), 0.0)
            probs = ex / tl.sum(ex, axis=0)
            prob_base = (b * num_drafts + e) * K
            tl.store(OutProbs + prob_base + c, probs, valid)
            noise = tl.load(Noise + prob_base + c, valid, 1.0)
            race = tl.where(
                valid & (probs > 0.0), probs.to(tl.float64) / tl.maximum(noise, 1e-300), -1.0
            )
            idx = tl.argmax(race, axis=0)
        else:
            idx = tl.argmax(s, axis=0)
        cand = tl.load(CandIds + (b * num_drafts + e) * K + idx.to(tl.int64))
        tl.store(OutIds + b * num_drafts + e, cand)
        prev = idx


def _walk_cpu(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    inv_temp: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    b, num_drafts, k, _ = scores.shape
    out_ids = candidate_ids.new_empty((b, num_drafts))
    out_probs = scores.new_empty((b, num_drafts, k)) if inv_temp is not None else None
    prev = torch.zeros(b, dtype=torch.long, device=scores.device)
    batch_idx = torch.arange(b, device=scores.device)
    for e in range(num_drafts):
        row = scores[batch_idx, e, prev]
        if inv_temp is not None:
            probs = (row * inv_temp).softmax(dim=-1)
            out_probs[:, e] = probs
            idx = categorical(probs)
        else:
            idx = row.argmax(dim=-1)
        out_ids[:, e] = candidate_ids[batch_idx, e, idx]
        prev = idx
    return out_ids, out_probs


@dataclass(frozen=True)
class CandidateSelector:
    """Low-rank bilinear successor scorer over top-k LM-head candidates."""

    hidden_projection: torch.Tensor  # BF16 [rank, H]
    predecessor_codebook: torch.Tensor  # BF16 [V, rank]
    successor_codebook: torch.Tensor  # BF16 [V, rank]
    top_k: int

    def scores(
        self, h_draft: torch.Tensor, logits: torch.Tensor, anchor_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(scores [..., E, K, K], candidate_ids [..., E, K])`` in FP32 / int64."""
        k = min(self.top_k, logits.shape[-1])
        unary_logits, candidate_ids = logits.float().topk(k, dim=-1)
        return self.pair_scores(h_draft, unary_logits, candidate_ids, anchor_id), candidate_ids

    def pair_scores(
        self,
        h_draft: torch.Tensor,
        unary_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        anchor_id: torch.Tensor,
    ) -> torch.Tensor:
        """Score every predecessor candidate (the anchor in row zero) against every successor.

        ``topk`` leaves the order of tied candidates unspecified, and the fused head lists
        them by ascending ID: pass its candidates to compare walks position by position.
        """
        k = candidate_ids.shape[-1]
        u = F.linear(h_draft, self.hidden_projection).float()
        batch_shape = candidate_ids.shape[:-2]
        anchor_row = anchor_id.reshape(*batch_shape, 1, 1).expand(*batch_shape, 1, k)
        pred_ids = torch.cat((anchor_row, candidate_ids[..., :-1, :]), dim=-2)
        a_pred = F.embedding(pred_ids, self.predecessor_codebook).float()
        b_cand = F.embedding(candidate_ids, self.successor_codebook).float()
        bilinear = torch.matmul(a_pred * u.unsqueeze(-2), b_cand.transpose(-1, -2))
        return unary_logits.unsqueeze(-2) + bilinear

    def _walk(
        self,
        scores: torch.Tensor,
        candidate_ids: torch.Tensor,
        *,
        inv_temp: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        unbatched = scores.ndim == 3
        if unbatched:
            scores = scores.unsqueeze(0)
            candidate_ids = candidate_ids.unsqueeze(0)
        scores = scores.contiguous()
        candidate_ids = candidate_ids.contiguous()
        b, num_drafts, k, _ = scores.shape
        if scores.is_cuda:
            out_ids = candidate_ids.new_empty((b, num_drafts))
            sampling = inv_temp is not None
            if sampling:
                noise = torch.empty((b, num_drafts, k), device=scores.device, dtype=torch.float64)
                noise.exponential_()
                out_probs = scores.new_empty((b, num_drafts, k))
            else:
                noise = out_probs = scores  # Unused when SAMPLING is False.
            bk = triton.next_power_of_2(k)
            with torch.cuda.device(scores.device):
                _selector_walk[(b,)](
                    scores,
                    candidate_ids,
                    noise,
                    out_ids,
                    out_probs,
                    num_drafts,
                    inv_temp or 0.0,
                    k,
                    bk,
                    sampling,
                    enable_fp_fusion=False,
                )
            if not sampling:
                out_probs = None
        else:
            out_ids, out_probs = _walk_cpu(scores, candidate_ids, inv_temp=inv_temp)
        if unbatched:
            out_ids = out_ids.squeeze(0)
            if out_probs is not None:
                out_probs = out_probs.squeeze(0)
        return out_ids, out_probs

    def propose(
        self, h_draft: torch.Tensor, logits: torch.Tensor, anchor_id: torch.Tensor
    ) -> torch.Tensor:
        """Greedy sequential walk returning int64 ``[..., E]`` draft token IDs."""
        scores, candidate_ids = self.scores(h_draft, logits, anchor_id)
        drafts, _ = self._walk(scores, candidate_ids)
        return drafts

    def sample(
        self,
        h_draft: torch.Tensor,
        logits: torch.Tensor,
        anchor_id: torch.Tensor,
        sampling: Sampling,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampled sequential walk returning ``(drafts [..., E], q [..., E, V])``."""
        scores, candidate_ids = self.scores(h_draft, logits, anchor_id)
        inv_temp = 1.0 / max(sampling.temperature, 1e-5)
        drafts, probs = self._walk(scores, candidate_ids, inv_temp=inv_temp)
        assert probs is not None
        q = logits.new_zeros(logits.shape, dtype=torch.float32)
        q.scatter_(-1, candidate_ids, probs)
        return drafts, q


@dataclass(frozen=True)
class DFlash2Layer:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q_proj: modelopt.Projection
    k_proj: modelopt.Projection
    v_proj: modelopt.Projection
    o_proj: modelopt.Projection
    gate_proj: modelopt.Projection
    up_proj: modelopt.Projection
    down_proj: modelopt.Projection
    attention_conv: DFlashGroupedConv
    mlp_conv: DFlashGroupedConv


@dataclass(frozen=True)
class DFlash2Weights:
    config: DFlash2Config
    fc: modelopt.Projection
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    layers: tuple[DFlash2Layer, ...]
    candidate_selector: CandidateSelector
    inv_freq: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every underlying tensor held by these weights, for device placement checks."""
        out: list[torch.Tensor] = []

        def add(obj: modelopt.Projection) -> None:
            if isinstance(obj, NVFP4):
                out.extend((obj.weight, obj.weight_scale, obj.weight_scale_2))
                if obj.input_scale is not None:
                    out.append(obj.input_scale)
            else:
                out.append(obj)

        add(self.fc)
        out.extend(
            (
                self.hidden_norm,
                self.norm,
                self.inv_freq,
                self.candidate_selector.hidden_projection,
                self.candidate_selector.predecessor_codebook,
                self.candidate_selector.successor_codebook,
            )
        )
        for layer in self.layers:
            out.extend(
                (
                    layer.input_layernorm,
                    layer.post_attention_layernorm,
                    layer.q_norm,
                    layer.k_norm,
                    layer.attention_conv.base_kernel,
                    layer.attention_conv.kernel_projection,
                    layer.mlp_conv.base_kernel,
                    layer.mlp_conv.kernel_projection,
                )
            )
            for proj in (
                layer.q_proj,
                layer.k_proj,
                layer.v_proj,
                layer.o_proj,
                layer.gate_proj,
                layer.up_proj,
                layer.down_proj,
            ):
                add(proj)
        return tuple(out)


def dflash2_weights_from_state_dict(
    config: DFlash2Config,
    state: dict[str, torch.Tensor],
    *,
    quantized: bool = False,
) -> DFlash2Weights:
    """Validate and package a DFlash-2 checkpoint state dict into ``DFlash2Weights``."""
    config.validate()
    h, m = config.hidden_size, config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    d = config.head_dim
    taps = len(config.target_layer_ids)
    conv_groups = h // config.conv_group_size
    conv_proj_rows = 2 * config.conv_kernel_size * conv_groups

    def bf16(key: str, *shape: int) -> torch.Tensor:
        tensor = state.get(key)
        if tensor is None or tensor.dtype != torch.bfloat16 or tensor.shape != shape:
            raise ValueError(f"{key}: expected BF16 {shape}")
        if not tensor.is_contiguous():
            raise ValueError(f"{key}: expected contiguous checkpoint storage")
        return tensor

    def projection(name: str, rows: int, cols: int) -> modelopt.Projection:
        if not quantized:
            return bf16(f"{name}.weight", rows, cols)
        if cols % 16:
            raise ValueError(f"{name}: NVFP4 requires group-16 aligned input width")
        w = state.get(f"{name}.weight")
        if w is None or w.dtype != torch.uint8 or w.shape != (rows, cols // 2):
            raise ValueError(f"{name}.weight: expected uint8 {(rows, cols // 2)}")
        s = state.get(f"{name}.weight_scale")
        if s is None or s.dtype != torch.float8_e4m3fn or s.shape != (rows, cols // 16):
            raise ValueError(f"{name}.weight_scale: expected float8_e4m3fn {(rows, cols // 16)}")
        s2 = state.get(f"{name}.weight_scale_2")
        if s2 is None or s2.dtype != torch.float32 or s2.shape not in ((), (1,)):
            raise ValueError(f"{name}.weight_scale_2: expected float32 () or (1,)")
        if s2.ndim == 1:
            s2 = s2.reshape(())
        return NVFP4(w, s, s2)

    def conv(prefix: str) -> DFlashGroupedConv:
        return DFlashGroupedConv(
            base_kernel=bf16(f"{prefix}.base_kernel", 2, config.conv_kernel_size, h),
            kernel_projection=bf16(f"{prefix}.kernel_projection.weight", conv_proj_rows, h),
            group_size=config.conv_group_size,
            block_size=config.block_size,
        )

    def layer(i: int) -> DFlash2Layer:
        p = f"layers.{i}."
        return DFlash2Layer(
            input_layernorm=bf16(f"{p}input_layernorm.weight", h),
            post_attention_layernorm=bf16(f"{p}post_attention_layernorm.weight", h),
            q_norm=bf16(f"{p}self_attn.q_norm.weight", d),
            k_norm=bf16(f"{p}self_attn.k_norm.weight", d),
            q_proj=projection(f"{p}self_attn.q_proj", q_dim, h),
            k_proj=projection(f"{p}self_attn.k_proj", kv_dim, h),
            v_proj=projection(f"{p}self_attn.v_proj", kv_dim, h),
            o_proj=projection(f"{p}self_attn.o_proj", h, q_dim),
            gate_proj=projection(f"{p}mlp.gate_proj", m, h),
            up_proj=projection(f"{p}mlp.up_proj", m, h),
            down_proj=projection(f"{p}mlp.down_proj", h, m),
            attention_conv=conv(f"{p}attention_conv"),
            mlp_conv=conv(f"{p}mlp_conv"),
        )

    hidden_norm = bf16("hidden_norm.weight", h)
    selector = CandidateSelector(
        hidden_projection=bf16(
            "candidate_selector.hidden_projection.weight", config.selector_rank, h
        ),
        predecessor_codebook=bf16(
            "candidate_selector.predecessor_codebook", config.vocab_size, config.selector_rank
        ),
        successor_codebook=bf16(
            "candidate_selector.successor_codebook", config.vocab_size, config.selector_rank
        ),
        top_k=config.selector_top_k,
    )
    return DFlash2Weights(
        config=config,
        fc=projection("fc", h, taps * h),
        hidden_norm=hidden_norm,
        norm=bf16("norm.weight", h),
        layers=tuple(layer(i) for i in range(config.num_hidden_layers)),
        candidate_selector=selector,
        inv_freq=ref.inverse_frequency(config, hidden_norm.device),
    )


def _validate_scale(key: str, tensor: torch.Tensor) -> None:
    if tensor.numel() == 1 and not 0 < tensor.item() < math.inf:
        raise ValueError(f"{key}: expected a finite positive scale")


def load_dflash2_weights(checkpoint: Path, *, device: str | torch.device) -> DFlash2Weights:
    """Load a BF16 or W4A16_NVFP4 ``DFlash2DraftModel`` directly from safetensors."""
    metadata = json.loads((checkpoint / "config.json").read_text())
    config = DFlash2Config.from_dict(metadata)
    config.validate()
    quantized = _is_nvfp4_assistant(metadata)
    target_device = torch.device(device)
    shards = sorted(checkpoint.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors files found in {checkpoint}")

    state: dict[str, torch.Tensor] = {}
    if can_parallel_h2d(target_device):

        def select_bulk(source) -> list[str]:
            return [
                key
                for key in source.offset_keys()
                if not (quantized and key.endswith(".weight_scale_2"))
            ]

        state = load_safetensors_cuda(shards, select_bulk, target_device)
        if quantized:
            for path in shards:
                with safe_open(path, framework="pt", device="cpu") as source:
                    for key in source.offset_keys():
                        if key.endswith(".weight_scale_2"):
                            tensor = source.get_tensor(key)
                            _validate_scale(key, tensor)
                            state[key] = tensor.to(target_device)
    else:
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as source:
                for key in source.offset_keys():
                    tensor = source.get_tensor(key)
                    if quantized and key.endswith(".weight_scale_2"):
                        _validate_scale(key, tensor)
                    state[key] = tensor.to(target_device)
    return dflash2_weights_from_state_dict(config, state, quantized=quantized)


@triton.jit(do_not_specialize=["capacity", "window"])
def _bidirectional_sliding_attn(
    Q,
    K,
    V,
    Positions,
    Out,
    capacity,
    window,
    scale,
    BLOCK_SIZE: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    hq = tl.program_id(1).to(tl.int64)
    hkv = hq // (NQ // NKV)

    pos = tl.load(Positions + b).to(tl.int64)
    k_start = tl.maximum(pos - window, 0)
    k_end = pos + BLOCK_SIZE

    q_offs = tl.arange(0, BM)
    q_valid = q_offs < BLOCK_SIZE
    q_idx = tl.minimum(q_offs, BLOCK_SIZE - 1)
    q_pos = pos + q_idx
    d_offs = tl.arange(0, BD)
    d_valid = d_offs < D

    q_ptr = Q + ((b * BLOCK_SIZE + q_idx[:, None]) * NQ + hq) * D + d_offs[None, :]
    q = tl.load(q_ptr, q_valid[:, None] & d_valid[None, :], 0.0)

    m_i = tl.full((BM,), -float("inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)

    kv_base = b * capacity * NKV * D + hkv * D
    n_offs = tl.arange(0, BN)
    qk_scale = scale * 1.4426950408889634

    num_keys = k_end - k_start
    for start in range(0, num_keys, BN):
        k_pos = k_start + start + n_offs
        k_in_bounds = k_pos < k_end
        kv_offs = kv_base + k_pos[:, None] * (NKV * D) + d_offs[None, :]
        mask_kv = k_in_bounds[:, None] & d_valid[None, :]
        k = tl.load(K + kv_offs, mask_kv, 0.0)
        v = tl.load(V + kv_offs, mask_kv, 0.0)

        scores = tl.dot(q, tl.trans(k)) * qk_scale
        dist = tl.abs(q_pos[:, None] - k_pos[None, :])
        visible = k_in_bounds[None, :] & (dist <= window)
        scores = tl.where(visible, scores, -float("inf"))

        tile_max = tl.max(scores, axis=1)
        has_any = tile_max > -float("inf")
        m_new = tl.where(has_any, tl.maximum(m_i, tile_max), m_i)
        safe_m = tl.where(m_new > -float("inf"), m_new, 0.0)
        alpha = tl.where(has_any & (m_i > -float("inf")), tl.math.exp2(m_i - safe_m), 1.0)
        p = tl.where(visible, tl.math.exp2(scores - safe_m[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    out = (acc / l_i[:, None]).to(tl.bfloat16)
    o_ptr = Out + ((b * BLOCK_SIZE + q_offs[:, None]) * NQ + hq) * D + d_offs[None, :]
    tl.store(o_ptr, out, q_valid[:, None] & d_valid[None, :])


def bidirectional_sliding_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Bidirectional sliding-window GQA for ``[B, block_size, nq, D]`` over ``[B, cap, nkv, D]``."""
    b, block_size, nq, d = q.shape
    capacity, nkv = k.shape[1], k.shape[2]
    if q.is_cuda:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        bm = max(16, triton.next_power_of_2(block_size))
        bn = 64
        bd = max(16, triton.next_power_of_2(d))
        with torch.cuda.device(q.device):
            _bidirectional_sliding_attn[(b, nq)](
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                positions.contiguous(),
                out,
                capacity,
                window,
                d**-0.5,
                block_size,
                nq,
                nkv,
                d,
                bm,
                bn,
                bd,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out

    offsets = torch.arange(block_size, device=q.device)
    outputs = []
    for i in range(b):
        pos = int(positions[i].item())
        start = max(0, pos - window)
        end = pos + block_size
        keys = torch.arange(start, end, device=q.device)
        distance = (pos + offsets[:, None]) - keys
        o = F.scaled_dot_product_attention(
            q[i].transpose(0, 1),
            k[i, start:end].transpose(0, 1),
            v[i, start:end].transpose(0, 1),
            attn_mask=distance.abs() <= window,
            enable_gqa=True,
        ).transpose(0, 1)
        outputs.append(o)
    return torch.stack(outputs, dim=0)


def _write_kv(
    weights: DFlash2Weights,
    cache: ref.Cache,
    i: int,
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    layer = weights.layers[i]
    config = weights.config
    shape = (len(x), config.num_key_value_heads, config.head_dim)
    k = _rms_norm(_linear(x, layer.k_proj).view(shape), layer.k_norm, config.rms_norm_eps)
    cache.k[i].index_copy_(0, positions, ref.rotate(k, cos, sin))
    cache.v[i].index_copy_(0, positions, _linear(x, layer.v_proj).view(shape))


@torch.no_grad()
def prefill_context(
    weights: DFlash2Weights,
    cache: ref.Cache,
    features: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Commit a variable-length prompt chunk to one sequence's cache."""
    config = weights.config
    context = _rms_norm(
        _linear(features.flatten(1), weights.fc), weights.hidden_norm, config.rms_norm_eps
    )
    cos, sin = _rotary_angles(positions, weights.inv_freq)
    for i in range(len(weights.layers)):
        _write_kv(weights, cache, i, context, positions, cos, sin)


@torch.no_grad()
def denoise_blocks(
    weights: DFlash2Weights,
    cache: ref.Cache,
    x: torch.Tensor,
    positions: torch.Tensor,
    offsets: torch.Tensor,
    slot_bases: torch.Tensor,
) -> torch.Tensor:
    """Run all DFlash-2 denoising layers for ``B`` independent blocks of ``block_size`` rows.

    ``x`` has shape ``[B * block_size, H]``, ``positions`` is ``[B]`` int32/int64 on device,
    ``offsets`` is ``[block_size]``, and ``slot_bases`` is ``[B, 1]`` int64 (``b * capacity``).
    CUDA-graph-capturable: performs no host reads.
    """
    config = weights.config
    b = positions.shape[0]
    block_size = config.block_size
    n = b * block_size
    nq, nkv, d = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    eps, window = config.rms_norm_eps, config.sliding_window
    capacity = cache.max_len

    row_positions = positions[:, None].long() + offsets[None, :]
    flat_positions = row_positions.reshape(-1)
    flat_slots = (slot_bases + row_positions).reshape(-1)
    cos, sin = _rotary_angles(flat_positions, weights.inv_freq)

    for i, layer in enumerate(weights.layers):
        y = _rms_norm(x, layer.input_layernorm, eps)
        y_in, attn_dout = layer.attention_conv.prepare(y)

        q = _rms_norm(_linear(y_in, layer.q_proj).view(n, nq, d), layer.q_norm, eps)
        k = _rms_norm(_linear(y_in, layer.k_proj).view(n, nkv, d), layer.k_norm, eps)
        v = _linear(y_in, layer.v_proj).view(n, nkv, d)
        q = ref.rotate(q, cos, sin)
        k = ref.rotate(k, cos, sin)

        k_layer = cache.k[i].view(b, capacity, nkv, d)
        v_layer = cache.v[i].view(b, capacity, nkv, d)
        k_layer.view(-1, nkv, d).index_copy_(0, flat_slots, k)
        v_layer.view(-1, nkv, d).index_copy_(0, flat_slots, v)

        out = bidirectional_sliding_attn(
            q.view(b, block_size, nq, d), k_layer, v_layer, positions, window
        ).reshape(n, nq * d)
        attn_out = _linear(out, layer.o_proj)
        x = x + layer.attention_conv.finish(attn_out, attn_dout)

        y = _rms_norm(x, layer.post_attention_layernorm, eps)
        y_in, mlp_dout = layer.mlp_conv.prepare(y)
        mlp_out = _linear(
            F.silu(_linear(y_in, layer.gate_proj)) * _linear(y_in, layer.up_proj),
            layer.down_proj,
        )
        x = x + layer.mlp_conv.finish(mlp_out, mlp_dout)

    return x


class DraftHead:
    """DFlash-2's proposal head without the reference's dense intermediates: top-16 lists
    of the BF16 draft rows ``h`` (``[E, H]``, or ``[B, E, H]`` with one anchor per block), then
    one ``DraftSelector`` launch that merges them, scores and walks.

    ``sample`` returns ``q`` in a buffer that the next call overwrites.
    """

    def __init__(
        self,
        selector: CandidateSelector,
        lm_head: modelopt.Projection,
        vocab: "VocabHead | None",
        shape: tuple[int, ...],
    ):
        from .draft_selector import DraftSelector

        words = len(lm_head.weight if isinstance(lm_head, NVFP4) else lm_head)
        if words != len(selector.successor_codebook):
            # The selector indexes its codebooks with the head's candidate IDs.
            raise ValueError("DFlash's candidate selector and LM head need one vocabulary")
        self.lm_head, self.vocab = lm_head, vocab
        # Its grid barrier counts stream-ordered launches: each runner builds its own.
        self.selector = DraftSelector(selector)
        device = selector.hidden_projection.device
        self.noise = torch.empty((*shape, 16), dtype=torch.float64, device=device)
        # The selector's launch clears and fills all of q, which must alias none of its inputs.
        self.q = torch.empty((*shape, words), dtype=torch.float32, device=device)

    def kernels(self) -> list[tuple]:
        return self.selector.kernels()

    def _lists(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The selector's partials: (int32 IDs, BF16 scores) ``[..., E, lists, 16]``."""
        if self.vocab is None:
            # Dense logits give a single list, in ``topk``'s order.
            scores, ids = _linear(h.flatten(0, -2), self.lm_head).topk(16)
            shape = (*h.shape[:-1], 1, 16)
            return ids.int().view(shape), scores.view(shape)
        if h.ndim == 2 or len(h) <= 4:
            # One list per CTA, and one pass over the head's weights for up to four blocks.
            return self.vocab.topk(h)
        ids, scores = zip(*(self.vocab.topk(block) for block in h), strict=True)
        return torch.stack(ids), torch.stack(scores)

    def propose(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.selector.propose(h, self._lists(h), anchor)

    def sample(
        self, h: torch.Tensor, anchor: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        partials = self._lists(h)
        self.noise.exponential_()
        return self.selector.sample(h, partials, anchor, sampling, noise=self.noise, q=self.q)


class ReferenceDFlash:
    """Propose a prefix of the DFlash-2 diffusion block, sharing target embed and lm_head.

    ``taps`` are zero-based target layer outputs. ``pos`` is the first uncommitted position,
    occupied by the anchor.
    """

    def __init__(self, checkpoint: Path, weights: ref.Weights, max_len: int, tokens: int):
        config = DFlash2Config.from_pretrained(checkpoint)
        config.validate()
        config.check_target(weights.config, max_len, tokens)
        self.taps = config.target_layer_ids

        device = weights.embed.device
        self.config = config
        self.weights = load_dflash2_weights(checkpoint, device=device)
        self.embed, self.lm_head = weights.embed, weights.lm_head
        self._embedding = modelopt.embedding
        self._norm = partial(_rms_norm, weight=self.weights.norm, eps=config.rms_norm_eps)
        self.vocab = None
        self.num_drafts = tokens - 1
        self.offsets = torch.arange(config.block_size, device=device)
        self.masks = torch.full((config.block_size - 1,), config.mask_token_id, device=device)
        self.slot_bases = torch.zeros((1, 1), dtype=torch.long, device=device)
        # Even a shorter verifier needs all noise rows: the masks attend to one another.
        self.cache = ref.Cache.empty(config, max_len + config.block_size - tokens, device=device)
        # Chat warms up from position one before any prefill.
        self.cache.k[:, 0].zero_()
        self.cache.v[:, 0].zero_()
        self._init_layers(config, device)

    def _init_layers(self, config: DFlash2Config, device: torch.device) -> None:
        pass

    @torch.no_grad()
    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Project BF16 [rows, taps, hidden] at absolute positions, including rejected rows.

        No frontier to rewind: the next proposal writes its own noise KV starting just
        after ``last``, and its attention interval ends at the end of that noise block.
        """
        prefill_context(self.weights, self.cache, features, positions)

    def _denoise(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return denoise_blocks(self.weights, self.cache, x, pos, self.offsets, self.slot_bases)

    @torch.no_grad()
    def _hidden(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Denoise [anchor, mask, ...] once and normalize every mask row.

        The fused norm and dense head take all of them, even for a shorter verifier.
        """
        x = self._embedding(torch.cat((anchor.reshape(1), self.masks)), self.embed)
        return self._norm(self._denoise(x, pos.reshape(1))[1:])

    @torch.no_grad()
    def _project(
        self, anchor: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(h_draft, raw_logits)`` of the draft rows, with dense logits."""
        h = self._hidden(anchor, pos)
        h_draft = h[: self.num_drafts]
        if self.vocab is not None:
            return h_draft, self.vocab(h)[: self.num_drafts]
        return h_draft, _linear(h_draft, self.lm_head)

    def logits(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Unary LM-head logits (FP32 ``[num_drafts, vocab]``), before candidate selection."""
        _, raw = self._project(anchor, pos)
        return raw.float()

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Greedy DFlash-2 draft proposal via the low-rank candidate selector."""
        h_draft, raw = self._project(anchor, pos)
        return self.weights.candidate_selector.propose(h_draft, raw, anchor.reshape(()))

    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampled DFlash-2 draft proposal with exact conditional distributions ``q``."""
        h_draft, raw = self._project(anchor, pos)
        return self.weights.candidate_selector.sample(h_draft, raw, anchor.reshape(()), sampling)


class DFlash(ReferenceDFlash):
    """GPU DFlash-2 drafter with fused context/KV commit where ``commit_kv.supported`` takes the
    assistant, one launch per denoising layer where ``layer.draft_fast_path`` selects it and, on
    B200, the ``DraftHead``: no dense logits when the NVFP4 ``VocabHead`` supplies its top-16
    lists."""

    def _init_layers(self, config: DFlash2Config, device: torch.device) -> None:
        from . import commit_kv, heads
        from .head_sm100 import VocabHead
        from .mlp import CommitContext

        # Not an import statement: compile keys follow those, and the commit kernels, which
        # import this module for its weights, must not pick up every layer kernel's sources.
        layer = importlib.import_module(".layer", __package__)
        tokens = self.num_drafts + 1
        self.context = self.kv = None
        if commit_kv.supported(config, tokens):
            self.context = CommitContext(self.weights, tokens)
            self.kv = commit_kv.CommitKV(self.weights, self.cache, tokens)
        self.layers = None
        if layer.draft_fast_path(config, self.cache):
            # Weights the layer kernel cannot bind denoise in PyTorch, as other shapes do.
            try:
                self.layers = layer.DraftLayers(self.weights, self.cache)
            except layer.layer_quant.UnsupportedRecipe:
                pass
        self.head = None
        hw = available_hardware(device)
        if (
            hw is not None
            and hw.b200_class
            and config.block_size == 16
            and heads.supported(16, 16, self.lm_head)
        ):
            self._embedding = heads.embedding
            self._norm = partial(heads.rms_norm, eps=config.rms_norm_eps, weight=self.weights.norm)
            if isinstance(self.lm_head, NVFP4):
                self.vocab = VocabHead(self.lm_head)
            # The selector takes 16 candidates. It was measured on B200-class GPUs only.
            if config.selector_top_k == 16 and config.selector_rank % 16 == 0:
                self.head = DraftHead(
                    self.weights.candidate_selector, self.lm_head, self.vocab, (self.num_drafts,)
                )

    def kernels(self) -> list[tuple]:
        calls = []
        for stage in (self.context, self.kv, self.layers, self.vocab, self.head):
            if stage is not None:
                calls += stage.kernels()
        return calls

    def _denoise(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self.layers is None:
            return super()._denoise(x, pos)
        return self.layers(x, pos.long())

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self.head is None:
            return super().propose(anchor, pos)
        return self.head.propose(self._hidden(anchor, pos)[: self.num_drafts], anchor)

    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.head is None:
            return super().sample(anchor, pos, sampling)
        return self.head.sample(self._hidden(anchor, pos)[: self.num_drafts], anchor, sampling)

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        # Prefill chunks have arbitrary lengths. SpecStep always supplies a full block
        # and a device-side accepted index; never read it back to size the launch.
        if last is None or self.kv is None:
            return super().commit(features, positions)
        self.kv(self.context(features), positions)
