"""PyTorch DFlash-2 components for block denoising and sequential proposal selection.

Each assistant supplies its layer projections and context cache. The two-tap convolutions
and bilinear candidate selector use the same BF16 checkpoint layout across families.
"""

from dataclasses import dataclass
from typing import Self

import torch
import torch.nn.functional as F

from .sampling import Sampling, categorical


def bf16(state: dict[str, torch.Tensor], key: str, *shape: int) -> torch.Tensor:
    tensor = state.get(key)
    if tensor is None or tensor.dtype != torch.bfloat16 or tensor.shape != shape:
        raise ValueError(f"{key}: expected BF16 {shape}")
    if not tensor.is_contiguous():
        raise ValueError(f"{key}: expected contiguous checkpoint storage")
    return tensor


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


@dataclass(frozen=True)
class DFlashGroupedConv:
    """Input/output dynamic grouped depthwise convolution wrapping a sublayer."""

    base_kernel: torch.Tensor  # BF16 [2, 2, H]
    kernel_projection: torch.Tensor  # BF16 [2 * 2 * (H // G), H]
    group_size: int
    block_size: int

    _conv = staticmethod(grouped_conv_ref)

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        prefix: str,
        *,
        hidden_size: int,
        group_size: int,
        block_size: int,
    ) -> Self:
        groups = hidden_size // group_size
        return cls(
            base_kernel=bf16(state, f"{prefix}.base_kernel", 2, 2, hidden_size),
            kernel_projection=bf16(
                state, f"{prefix}.kernel_projection.weight", 4 * groups, hidden_size
            ),
            group_size=group_size,
            block_size=block_size,
        )

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, h = x.shape
        groups = h // self.group_size
        delta = F.linear(x, self.kernel_projection).view(n, 2, 2, groups)
        delta_in = delta[:, 0]
        delta_out = delta[:, 1]
        return self._conv(
            x, self.base_kernel[0], delta_in, self.block_size, self.group_size
        ), delta_out

    def finish(self, y: torch.Tensor, delta_out: torch.Tensor) -> torch.Tensor:
        return self._conv(y, self.base_kernel[1], delta_out, self.block_size, self.group_size)


@dataclass(frozen=True)
class CandidateSelector:
    """Low-rank bilinear successor scorer over top-k LM-head candidates."""

    hidden_projection: torch.Tensor  # BF16 [rank, H]
    predecessor_codebook: torch.Tensor  # BF16 [V, rank]
    successor_codebook: torch.Tensor  # BF16 [V, rank]
    top_k: int

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        *,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
    ) -> Self:
        return cls(
            hidden_projection=bf16(
                state, "candidate_selector.hidden_projection.weight", rank, hidden_size
            ),
            predecessor_codebook=bf16(
                state, "candidate_selector.predecessor_codebook", vocab_size, rank
            ),
            successor_codebook=bf16(
                state, "candidate_selector.successor_codebook", vocab_size, rank
            ),
            top_k=top_k,
        )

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

    def _walk_batched(
        self,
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
        out_ids, out_probs = self._walk_batched(scores, candidate_ids, inv_temp=inv_temp)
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
