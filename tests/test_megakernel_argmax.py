"""Greedy vocabulary reductions: first maximum, including ties across tile boundaries."""

from functools import partial

import pytest
import torch
import triton

from mega_decode.glimmer import head_sm100, ref
from mega_decode.inkling import dspark
from mega_decode.inkling.draft import DSparkMegakernel
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.spec import split_argmax
from mega_decode.qwen4.mtp_kernel import ARGMAX_TILE, draft_argmax

from .test_inkling_draft_kernel import CONFIG


def glimmer_argmax(scores: torch.Tensor, *, target: bool) -> torch.Tensor:
    """Feed the fused head's key table and final reduction with per-warp partials."""
    config = ref.MuseGlimmerTextConfig() if target else None
    keys = head_sm100.greedy_keys(config, current_device() if target else scores.device).cpu()
    ctas = 152
    partials = torch.full((len(scores), ctas, 4), torch.iinfo(torch.int32).min, dtype=torch.int32)
    # The short vocabulary reaches only the first two CTAs. Each warp owns 32
    # consecutive words per tile; the key's low half breaks ties by local offset.
    for cta in range(2):
        start = cta * head_sm100.TILES // ctas * head_sm100.M
        end = (cta + 1) * head_sm100.TILES // ctas * head_sm100.M
        bits = scores[:, start:end].bfloat16().view(torch.int16).int() & 0xFFFF
        offset = torch.arange(bits.size(1))
        warp = offset % head_sm100.M // 32
        partials[:, cta].scatter_reduce_(
            1, warp.expand_as(bits), keys[bits] - offset.int(), "amax"
        )
    return head_sm100._winners(partials)


def qwen4_argmax(scores: torch.Tensor) -> torch.Tensor:
    out = torch.empty(len(scores), device="cuda", dtype=torch.long)
    winners = out.new_empty(triton.cdiv(scores.size(1), ARGMAX_TILE))
    for row, token in zip(scores.cuda(), out.split(1), strict=True):
        draft_argmax(row, None, winners, token)
    return out


def inkling_argmax(scores: torch.Tensor) -> torch.Tensor:
    # A zero base and fold projection leave the fold bias as the pre-softcap logit.
    vocab = scores.size(1)
    weights = dspark.random_weights(CONFIG, vocab, vocab, device="cuda")
    weights.fold_weight.zero_()
    drafter = DSparkMegakernel(weights, 64, num_drafts=1)
    anchor = torch.zeros(1, device="cuda", dtype=torch.long)
    out = []
    for row in scores:
        weights.fold_bias.copy_(row)
        out.append(drafter.markov(anchor).clone())
    return torch.cat(out)


@pytest.mark.parametrize(
    "argmax,requires,nan_winner",
    [
        pytest.param(split_argmax, None, 1023, id="split"),
        pytest.param(partial(glimmer_argmax, target=False), None, 1023, id="glimmer-draft"),
        pytest.param(
            partial(glimmer_argmax, target=True), "requires_cuda", 1023, id="glimmer-target"
        ),
        pytest.param(qwen4_argmax, "requires_qwen4_gpu", 1023, id="qwen4-mtp"),
        # DSpark masks NaNs to -inf after softcapping, unlike the other greedy heads.
        pytest.param(inkling_argmax, "requires_sm100_or_sm121", 4, id="inkling-dspark"),
    ],
)
@torch.no_grad()
def test_greedy_argmax_contract(argmax, requires, nan_winner, request):
    if requires:
        request.getfixturevalue(requires)
    scores = torch.full((5, 1283), -torch.inf)
    scores[0, [511, 512, 1280]] = 2
    scores[1, 511] = -0.0
    scores[1, [1024, 1280]] = 0.0
    scores[2, 4] = torch.inf
    scores[2, [1023, 1281]] = torch.nan
    scores[3, -1] = -3  # Last real entry wins; padding must not win even in the all -inf row.
    assert argmax(scores).tolist() == [511, 511, nan_winner, 1282, 0]
