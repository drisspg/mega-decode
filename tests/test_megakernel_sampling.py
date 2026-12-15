"""Tie-preserving top-k/nucleus filtering vs an independent full-sort FP64 law."""

import math

import pytest
import torch

from mega_decode.megakernel.sampling import probabilities, tiled_categorical


def sorted_reference(logits, temperature, k, p):
    scores, ids = logits.double().sort(stable=True, descending=True)
    if k:
        kept = scores >= scores[k - 1]
        scores, ids = scores[kept], ids[kept]
    weights = ((scores - scores[0]) / temperature).exp()
    counts = weights.cumsum(0)
    length = int(torch.searchsorted(counts, p * counts[-1])) + 1
    weights = weights[:length]
    return torch.zeros_like(logits).scatter_(0, ids[:length], (weights / weights.sum()).float())


@pytest.mark.parametrize("k,p", [(0, 0.95), (1, 0.95), (20, 1.0), (20, 0.95), (300, 0.01)])
def test_filtered_selection_matches_full_sort(k, p):
    # A ragged final tile, conflicting tile maxima, a long noncontiguous kth tie and
    # all top scores concentrated in a single tile (ranking tiles alone isn't enough).
    scores = torch.randint(-5, 6, (2, 33701), generator=torch.Generator().manual_seed(71)).float()
    scores[0, -64:] += 20
    scores[1, ::1024] = 6
    actual = probabilities(scores, 0.75, k, p)
    expected = torch.stack([sorted_reference(row, 0.75, k, p) for row in scores])
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=2e-6)


@pytest.mark.parametrize("p,count", [(0.5, 1024), (math.nextafter(0.5, 1.0), 1025)])
def test_nucleus_crosses_exact_mass_inside_a_tie_flood(p, count):
    logits = torch.zeros(4096)
    logits[1::2] = -torch.inf
    expected = torch.zeros_like(logits)
    expected[: 2 * count : 2] = 1.0 / count
    torch.testing.assert_close(probabilities(logits, 1.0, 20, p), expected, atol=0, rtol=1e-7)


@pytest.mark.parametrize("width", [32, 4096])
def test_top_k_cannot_turn_an_invalid_logit_row_into_zero_mass(width):
    logits = torch.zeros((2, width))
    logits[0, -1] = torch.nan
    p = probabilities(logits, 1.0, 20, 0.95)
    assert p[0].isnan().all()
    torch.testing.assert_close(p[1].sum(), torch.tensor(1.0))


@pytest.mark.parametrize("k,p", [(0, 1.0), (0, 0.9), (3, 1.0), (3, 0.9)])
def test_extreme_temperature_keeps_impossible_tokens_impossible(k, p):
    logits = torch.tensor([1.0, -2.0, -torch.inf, -torch.inf], dtype=torch.bfloat16)
    actual = probabilities(logits, 1e300, k, p)
    torch.testing.assert_close(actual, torch.tensor([0.5, 0.5, 0.0, 0.0]))
    assert probabilities(logits, 1.0, k, p).dtype == torch.float32


def test_tiled_draw_weights_tiles_by_mass_not_population():
    # One token in the first tile, two in the last (partial) tile; the middle is empty.
    weights = torch.zeros(1031)
    indices = [0, 1024, 1030]
    weights[indices] = torch.tensor([2, 7, 1]).float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(931)
        draws = tiled_categorical(weights.expand(8192, -1))
    counts = draws.bincount(minlength=weights.numel())
    assert counts[indices].sum() == draws.numel()
    torch.testing.assert_close(
        counts[indices] / draws.numel(),
        weights[indices] / 10,
        rtol=0,
        atol=3 / draws.numel() ** 0.5,
    )
