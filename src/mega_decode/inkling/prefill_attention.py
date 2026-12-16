"""Inkling prefill attention over a chunk and its cached prefix, without a dense score matrix."""

import torch


def flex_attend(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    full: bool,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """``ref.Kernels(attend=flex_attend)`` for host-sliced prefill. The last Q-length keys
    are the chunk, even after ``ref.attention`` trims a sliding layer's cached prefix."""
    from mega_decode.inkling.prefill_attn_kernel import prefill_attend

    return prefill_attend(q, keys, values, rel_logits, sinks, full, positions)
