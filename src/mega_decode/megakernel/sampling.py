"""Device-side next-token distributions for plain and speculative decoding.

Top-k includes *all* ties at the kth logit. Nucleus sampling keeps the shortest prefix
reaching top_p, in descending score then ascending token-ID order. On a large vocabulary
we need only k scores and a count of their boundary ties, not a vocabulary-wide sort.
"""

import sys
from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.nn.functional as F

SELECT_TILE = 128
DRAW_TILE = 512  # ~sqrt(Qwen4's vocab): balance the two categorical races


class Sampling(NamedTuple):
    """An immutable decode/graph policy. Nonpositive temperature selects greedy decode."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0


GREEDY = Sampling()


def _tiles(x: torch.Tensor, width: int, pad: float = 0) -> torch.Tensor:
    if tail := -x.shape[-1] % width:
        x = F.pad(x, (0, tail), value=pad)
    return x.unflatten(-1, (-1, width))


def _top_values(logits: torch.Tensor, k: int) -> torch.Tensor:
    if logits.shape[-1] <= k * SELECT_TILE:
        return logits.topk(k).values
    tiles = _tiles(logits, SELECT_TILE, -torch.inf)
    # No omitted tile can contain a score *above* the global kth: k other tiles
    # each contain at least its maximum. Ties at kth are counted separately below.
    best = tiles.amax(-1).topk(k).indices
    candidates = tiles.gather(-2, best.unsqueeze(-1).expand(*best.shape, SELECT_TILE))
    return candidates.flatten(-2).topk(k).values


def _k_nucleus(logits: torch.Tensor, temperature: float, k: int, p: float) -> torch.Tensor:
    scores = _top_values(logits, k)
    maximum, kth = scores[..., :1], scores[..., -1:]
    temperature = max(temperature, sys.float_info.min)
    weights = ((scores.double() - maximum) / temperature).exp()
    prefix = weights.cumsum(-1)
    extra = (logits == kth).sum(-1, keepdim=True) - (scores == kth).sum(-1, keepdim=True)
    normalizer = prefix[..., -1:] + extra * weights[..., -1:]
    if p == 1.0:
        keep = logits >= kth
    else:
        # If the crossing is past the k available scores it is in the kth tie.
        mass = normalizer * p
        last = (prefix < mass).sum(-1, keepdim=True).clamp_max(k - 1)
        cutoff, unit = scores.gather(-1, last), weights.gather(-1, last)
        higher = (scores > cutoff).sum(-1, keepdim=True)
        before = F.pad(prefix, (1, 0)).gather(-1, higher)
        floor = ((mass - before) / unit).floor().long()
        needed = (floor + (before + floor * unit < mass)).clamp_min(1)

        # Locate the needed-th tied ID: scan only tile counts, then one tile.
        ties = _tiles(logits == cutoff, DRAW_TILE)
        counts = ties.sum(-1)
        ends = counts.cumsum(-1)
        needed = torch.minimum(needed, ends[..., -1:])
        tile = (ends < needed).sum(-1, keepdim=True)
        rank = needed - (ends - counts).gather(-1, tile)
        hits = ties.gather(-2, tile.unsqueeze(-1).expand(*tile.shape, DRAW_TILE)).squeeze(-2)
        last_id = tile * DRAW_TILE + (hits.cumsum(-1) < rank).sum(-1, keepdim=True)
        ids = torch.arange(logits.shape[-1], device=logits.device)
        keep = (logits > cutoff) | ((logits == cutoff) & (ids <= last_id))
        normalizer = before + needed * unit
    # Mask *before* subtracting the maximum so an invalid (NaN) row stays invalid.
    x = _temperature_logits(logits, temperature).masked_fill(~keep, -torch.inf)
    return (((x - maximum) / temperature).exp() / normalizer.float()).float()


def _temperature_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    # Casting a tiny/huge finite temperature to fp32 can give a zero/infinite divisor.
    return logits.float() if 1e-30 <= temperature <= 1e30 else logits.double()


def _temperature_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 1.0:
        return logits.softmax(-1, dtype=torch.float32)
    logits = _temperature_logits(logits, temperature)
    if temperature < 1e-30:
        logits = logits - logits.amax(-1, keepdim=True)
        temperature = max(temperature, sys.float_info.min)
    return (logits / temperature).softmax(-1).float()


def probabilities(
    logits: torch.Tensor, temperature: float, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Normalize vocabulary rows at positive temperature after top-k, then top-p filtering."""
    if 0 < top_k < logits.shape[-1]:
        return _k_nucleus(logits, temperature, top_k, top_p)
    if top_p == 1.0:
        return _temperature_softmax(logits, temperature)
    scores, ids = logits.sort(dim=-1, descending=True, stable=True)
    probs = _temperature_softmax(scores, temperature)
    mass = probs.cumsum(-1, dtype=torch.float64)
    probs = probs.masked_fill(F.pad(mass[..., :-1] >= top_p * mass[..., -1:], (1, 0)), 0)
    return torch.empty_like(probs).scatter_(-1, ids, probs / probs.sum(-1, keepdim=True))


def categorical(weights: torch.Tensor) -> torch.Tensor:
    """Draw from nonnegative, unnormalized weights by an exponential race, without host sync."""
    # CUDA's fp32 exponential floor can make rare tokens impossible to draw.
    noise = torch.empty_like(weights, dtype=torch.float64).exponential_()
    return (weights / noise).argmax(-1)


def tiled_categorical(weights: torch.Tensor) -> torch.Tensor:
    """Draw a tile by its mass, then a token within it; O(V/tile + tile) random variates."""
    tiles = _tiles(weights, DRAW_TILE)
    tile = categorical(tiles.sum(-1, dtype=torch.float64)).unsqueeze(-1)
    chosen = tiles.gather(-2, tile.unsqueeze(-1).expand(*tile.shape, DRAW_TILE)).squeeze(-2)
    return tile.squeeze(-1) * DRAW_TILE + categorical(chosen)


@lru_cache(maxsize=32)
def _compiled(fn: Callable, shape: torch.Size, sampling: Sampling) -> Callable:
    # A new launch policy/model must not exhaust another CUDA graph's recompilation budget.
    return torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        isolate_recompiles=True,
        options={"fallback_random": True},
    )


def use_tiles(logits: torch.Tensor, k: int) -> bool:
    return 0 < k < logits.shape[-1] and logits.shape[-1] > DRAW_TILE


def sampling_region(fn: Callable, logits: torch.Tensor, sampling: Sampling) -> Callable:
    if logits.is_cuda and use_tiles(logits, sampling.top_k):
        return _compiled(fn, logits.shape, sampling)
    return fn


def _draw(logits: torch.Tensor, sampling: Sampling) -> tuple[torch.Tensor, torch.Tensor]:
    probs = probabilities(logits, *sampling)
    draw = tiled_categorical if use_tiles(logits, sampling.top_k) else categorical
    return draw(probs), probs


def sample_logits(logits: torch.Tensor, sampling: Sampling) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the token and the exact conditional used to draw it (needed for verification)."""
    draw = sampling_region(_draw, logits, sampling)
    return draw(logits, sampling)


def _draw_rows(logits: torch.Tensor, sampling: Sampling) -> torch.Tensor:
    return tiled_categorical(probabilities(logits, *sampling))


def draw_rows(logits: torch.Tensor, sampling: Sampling) -> torch.Tensor:
    """One token for each row of a verified block. A race over the whole vocabulary for every
    row would cost too much, so always draw a tile first."""
    return sampling_region(_draw_rows, logits, sampling)(logits, sampling)
