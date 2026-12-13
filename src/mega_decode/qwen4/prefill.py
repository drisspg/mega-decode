"""Token-batched Qwen4 prompt processing, shared by all decode backends."""

from collections.abc import Callable
from functools import partial

import torch

from mega_decode.qwen4 import fast, prefill_attention, prefill_gdn, ref

# Bound the routed activations (eight rows per token) independently of the KV capacity.
CHUNK = 16384

KERNELS = ref.Kernels(
    moe=fast.compile_rows(fast.grouped_moe),
    ple=fast.compile_rows(ref.ple),
    hyper_connection=fast.compile_rows(partial(ref.hyper_connection, joint_projection=True)),
    inject=fast.compile_rows(ref.inject),
    linear_attention=prefill_gdn.linear_attention,
    indexed_attention=prefill_attention.indexed_attention,
)


@torch.no_grad()
def prefill_prompt(
    weights: ref.Qwen4Weights,
    cache: ref.Qwen4Cache,
    ids: list[int],
    start: int,
    commit: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Feed the uncached suffix, optionally committing MTP features, and score its last row."""
    end = start + len(ids)
    if not 0 <= start < end <= cache.max_len:
        raise ValueError(
            f"empty or out-of-bounds prefill [{start}, {end}) for capacity {cache.max_len}"
        )
    tokens = torch.tensor(ids, device=weights.embed.device)
    for chunk in tokens.split(CHUNK):
        end = start + chunk.numel()
        rows = torch.arange(start, end, device=tokens.device)
        h = ref.hidden_states(weights, chunk, rows, start, cache, KERNELS)
        if commit is not None:
            commit(h, rows)
        start = end
    return ref.project_logits(weights, h[-1:])[0]
