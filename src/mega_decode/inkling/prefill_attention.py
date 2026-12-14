"""Inkling prefill attention over a chunk and its cached prefix, without a dense score matrix."""

import torch
from torch.nn.attention.flex_attention import AuxRequest, flex_attention


@torch.compile(fullgraph=True, dynamic=True)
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
    if positions is not None:
        raise ValueError("flex_attend requires a host start position for prefill")
    prefix = keys.shape[1] - q.shape[1]
    extent = rel_logits.shape[-1]

    def relative_score(score, b, h, query, key):
        distance = query + prefix - key
        bias = rel_logits[h, query, distance.clamp(0, extent - 1)]
        visible = distance >= 0
        if full:
            bias = torch.where(distance < extent, bias, 0.0)
        else:
            visible = visible & (distance < extent)
        return torch.where(visible, score + bias, -float("inf"))

    out, aux = flex_attention(
        q[None],
        keys[None],
        values[None],
        score_mod=relative_score,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options={"BACKEND": "TRITON"},
    )
    # The sink has zero value. Its only effect is to scale by Z / (Z + exp(sink)).
    weight = torch.sigmoid(aux.lse[0, ..., None] - sinks)
    return (out[0].float() * weight).to(q.dtype)
