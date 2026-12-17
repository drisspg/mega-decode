"""Host oracle for Qwen4's greedy speculative decoding. The target feeds an anchor and its
proposed successors; only drafts matching the target's greedy prefix are accepted. The next
anchor is the target's prediction at the first mismatch, or its bonus token if all match.

``verify_chunk=1`` is plain one-token greedy decode, bit for bit. Verifying the block in
larger chunks uses the same causal recurrence but different GEMM shapes: the target can choose
a different token on a near tie. Every verified position leaves a GDN state in the ring, not
just the last position as in the HF chunked prefill. Rejected positions can thus be overwritten
without a replay of the accepted prefix.
"""

from collections.abc import Iterable
from functools import partial

import torch

from mega_decode.megakernel.spec import DraftModel, SpecResult, greedy_host_loop
from mega_decode.qwen4 import ref
from mega_decode.qwen4.spec import check_rewind, verify_block


def spec_max_len(config: ref.Qwen4Config, prompt_len: int, max_new: int, num_drafts: int) -> int:
    """Group-aligned cache capacity including the final speculative overrun. The last
    possible anchor fed is generated token ``max_new - 1``; the last emitted one is not fed."""
    if min(prompt_len, max_new, num_drafts) < 1:
        raise ValueError(
            "speculation needs a nonempty prompt, max_new >= 1 and at least one draft"
        )
    end = prompt_len if max_new == 1 else prompt_len + max_new - 1 + num_drafts
    group = config.index_group
    return (end + group - 1) // group * group


@torch.no_grad()
def speculative_generate(
    weights: ref.Qwen4Weights,
    drafter: DraftModel,
    prompt: torch.Tensor,
    max_new: int,
    *,
    cache: ref.Qwen4Cache,
    stops: Iterable[int] = (),
    verify_chunk: int | None = None,
    kernels: ref.Kernels | None = None,
) -> SpecResult:
    """Generate up to ``max_new`` tokens from a fresh target cache and drafter. ``cache``
    holds ``spec_max_len(...)`` positions; the MTP drafter reads token IDs from its ``tokens``.
    Prompt prefill uses the normal HF oracle. A verify step feeds every proposed token, even
    past a mismatch, checking all ``num_drafts`` proposals in chunks of ``verify_chunk`` (None:
    one whole block). The drafter's ``commit`` must accept arbitrary prompt and accepted-prefix
    lengths (e.g. ``mtp.MTPDrafter``). ``megakernel.spec.SpecStep`` defines the device loop."""
    k = drafter.num_drafts + 1
    chunk = k if verify_chunk is None else verify_chunk
    if not 1 <= chunk <= k:
        raise ValueError(f"verify_chunk must be in 1 .. {k}, got {chunk}")
    if prompt.ndim != 1:
        raise ValueError("prompt must be a 1-D tensor of token IDs")
    capacity = spec_max_len(weights.config, prompt.numel(), max_new, drafter.num_drafts)
    if cache.max_len < capacity:
        raise ValueError(
            f"speculative decode needs {capacity} cache positions, got {cache.max_len}"
        )
    check_rewind(weights.config, drafter.num_drafts)
    positions = torch.arange(capacity, device=prompt.device)
    pos = prompt.numel()  # next anchor's absolute position
    logits = ref.forward_tokens(
        weights, prompt, 0, cache, kernels=kernels,
        observe=partial(drafter.commit, positions=positions[:pos]),
    )  # fmt: skip

    def verify(block: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        features, predictions = [], []
        for offset in range(0, k, chunk):
            ids = block[offset : offset + chunk]
            logits, hidden = verify_block(weights, ids, pos + offset, cache, kernels)
            features.append(hidden)
            predictions.append(logits.argmax(-1))
        return torch.cat(predictions), torch.cat(features)

    return greedy_host_loop(
        logits,
        pos,
        max_new,
        propose=lambda anchor, start: drafter.propose(anchor, positions[start : start + 1]),
        verify=verify,
        commit=drafter.commit,
        stops=stops,
    )
