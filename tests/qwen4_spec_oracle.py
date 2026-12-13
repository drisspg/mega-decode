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
from dataclasses import dataclass, field
from functools import partial

import torch

from mega_decode.megakernel.spec import DraftModel, greedy_prefix
from mega_decode.qwen4 import ref
from mega_decode.qwen4.spec import check_rewind, verify_block


@dataclass
class SpecResult:
    """Generated tokens, including a terminal stop if reached. Per untruncated verify step,
    ``accepted`` counts the matching prefix and ``matches`` records all draft/target matches."""

    tokens: list[int]
    accepted: list[int] = field(default_factory=list)
    matches: list[list[bool]] = field(default_factory=list)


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
    stops = set(stops)
    positions = torch.arange(capacity, device=prompt.device)
    pos = prompt.numel()  # next anchor's absolute position
    offsets = torch.arange(1, k + 1, device=prompt.device)
    logits = ref.forward_tokens(
        weights, prompt, 0, cache, kernels=kernels,
        observe=partial(drafter.commit, positions=positions[:pos]),
    )  # fmt: skip
    anchor = logits.argmax().reshape(1)
    result = SpecResult(tokens=[int(anchor.item())])

    while len(result.tokens) < max_new and result.tokens[-1] not in stops:
        drafts = drafter.propose(anchor, positions[pos : pos + 1])
        block = torch.cat([anchor, drafts])
        features, predictions = [], []
        for offset in range(0, k, chunk):
            ids = block[offset : offset + chunk]
            logits, hidden = verify_block(weights, ids, pos + offset, cache, kernels)
            features.append(hidden)
            predictions.append(logits.argmax(-1))
        verified = torch.cat(predictions)
        count, matches = greedy_prefix(drafts, verified, offsets)
        fed, *tokens = torch.cat([count.reshape(1), verified]).tolist()
        result.matches.append(matches.tolist())
        result.accepted.append(fed - 1)
        drafter.commit(torch.cat(features)[:fed], positions[pos : pos + fed])
        pos += fed
        anchor = verified[fed - 1 : fed]
        for token in tokens[:fed]:
            result.tokens.append(token)
            if token in stops or len(result.tokens) == max_new:
                break
    return result
