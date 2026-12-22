"""DFlash-2 compact vocabulary projection and cooperative selector, without a checkpoint."""

import math

import pytest
import torch

from mega_decode.glimmer.dims import H
from mega_decode.glimmer.head_sm100 import TILES, HeadKernel, M, VocabHead, compile_head
from mega_decode.glimmer.modelopt import NVFP4, VOCAB
from mega_decode.megakernel.constants import SMEM_BYTES, STRICT_CHECKS
from mega_decode.megakernel.dflash import CandidateSelector
from mega_decode.megakernel.draft_selector import DraftSelector, SelectorKernel, compile_selector
from mega_decode.megakernel.sampling import Sampling
from mega_decode.megakernel.topk import MAX_LISTS
from tools.verify.ptx_worker import cute_ptx

from .test_glimmer_layer import _graph_names


@pytest.mark.parametrize("arch, ctas", [("sm_100a", 148), ("sm_103a", 152), ("sm_121a", None)])
def test_offline_ptx(arch, ctas):
    calls = [
        (compile_selector, SelectorKernel.get_or_build(False, **STRICT_CHECKS)),
        (compile_selector, SelectorKernel.get_or_build(True, **STRICT_CHECKS)),
    ]
    if ctas is not None:  # Only datacenter Blackwell has tcgen05 for the NVFP4 head.
        for n, grid in ((16, ctas), (32, ctas), (64, 2 * ctas)):
            op = HeadKernel.get_or_build(grid, False, topk=True, rows=n, **STRICT_CHECKS)
            calls.append((compile_head, op))
    for fn, op in calls:
        ptx = cute_ptx(op.get_name(), (fn, op, arch))
        assert f".target {arch}".encode() in ptx
        assert b".entry " in ptx and op.get_name().encode() in ptx


def selector(vocab: int, hidden: int = H, rank: int = 256) -> CandidateSelector:
    def weights(n, k, scale):
        return torch.randn(n, k, device="cuda").mul_(scale).bfloat16()

    return CandidateSelector(
        weights(rank, hidden, hidden**-0.5),
        weights(vocab, rank, 0.2),
        weights(vocab, rank, 0.2),
        16,
    )


def draw_rows(
    scores: torch.Tensor, ids: torch.Tensor, drafts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each draft's candidate slot and the score row it was drawn from: the row of the previous
    draft's slot, row zero (the anchor's) for the first."""
    chosen = ids == drafts[..., None]
    assert chosen.any(-1).all()
    slot = chosen.int().argmax(-1)
    prev = torch.nn.functional.pad(slot[..., :-1], (1, 0))
    row = scores.gather(-2, prev[..., None, None].expand_as(ids.unsqueeze(-2))).squeeze(-2)
    return slot, row


def check_walk(
    model, h, logits, anchor, drafts, *, q=None, noise=None, sampling=None, ties_by_id=False
):
    # torch.topk leaves the order of tied candidates unspecified: use it only on distinct
    # shortlists or for a single list that came from it. The NVFP4 head lists ties by
    # ascending ID. Check each decision conditional on the actual prefix, so a near tie
    # can't mask a later wrong transition.
    if ties_by_id:
        order = logits.float().sort(dim=-1, descending=True, stable=True)
        unary, ids = (t[..., :16].contiguous() for t in order)
        scores = model.pair_scores(h, unary, ids, anchor)
    else:
        scores, ids = model.scores(h, logits, anchor)
    slot, row = draw_rows(scores, ids, drafts)

    # A different FP32 tree can put u on the other side of a BF16 midpoint.
    # Around an independent FP64 projection take four RMS accumulation errors
    # for these unit-variance inputs. Propagate only possible BF16 crossings
    # through the actual codebooks. Otherwise the score allowance is 4e-6.
    w = model.hidden_projection
    exact = torch.nn.functional.linear(h.double(), w.double())
    radius = 4 * h.shape[-1] ** 0.5 * torch.finfo(torch.float32).eps
    u = torch.nn.functional.linear(h, w).float()
    delta = torch.maximum(
        (exact + radius).bfloat16().float() - u, u - (exact - radius).bfloat16().float()
    )
    previous = torch.cat((anchor.reshape(*drafts.shape[:-1], 1), drafts[..., :-1]), dim=-1)
    a = model.predecessor_codebook[previous].float()
    b = model.successor_codebook[ids].float()
    bound = ((a.abs() * delta).unsqueeze(-2) * b.abs()).sum(-1).amax(-1) + 4e-6
    if q is None:
        best, index = row.topk(2)
        assert ((best[..., 0] - best[..., 1] <= 2 * bound) | (index[..., 0] == slot)).all()
        return

    # Softmax's infinity-norm Lipschitz constant is 1/2; allow 1e-6 for
    # FP32 exponentiation and normalization. The race must use q itself.
    temp = max(sampling.temperature, 1e-5)
    expected = (row / temp).softmax(-1)
    probs = q.gather(-1, ids)
    assert (probs >= 0).all() and torch.count_nonzero(q) == torch.count_nonzero(probs)
    assert ((q.sum(-1) - 1).abs() < 1e-5).all()
    assert ((expected - probs).abs().amax(-1) <= 1e-6 + bound / (2 * temp)).all()
    assert torch.equal(slot, (probs.double() / noise.clamp_min(1e-300)).argmax(-1))


def strips(raw, ctas):
    boundaries = torch.arange(ctas + 1, device=raw.device) * TILES // ctas * M
    strip = (TILES + ctas - 1) // ctas * M
    words = boundaries[:-1, None] + torch.arange(strip, device=raw.device)
    valid = (words < boundaries[1:, None]) & (words < VOCAB)
    scores = raw[..., words.clamp_max(VOCAB - 1)].masked_fill_(~valid, -torch.inf)
    expected, order = scores.sort(dim=-1, descending=True, stable=True)
    return (boundaries[:-1, None] + order[..., :16]).int(), expected[..., :16].contiguous()


@pytest.mark.usefixtures("seed_torch", "requires_b200", "release_cuda_memory")
def test_top16_matches_every_strip_including_padding_and_ties():
    with torch.device("cuda"):
        codes = torch.randint(256, (VOCAB, H // 2), dtype=torch.uint8)
        scales = torch.rand(VOCAB, H // 16).to(torch.float8_e4m3fn)
        h = torch.randn(60, H, dtype=torch.bfloat16)
        weight = NVFP4(codes, scales, torch.tensor(0.015))
    head = VocabHead(weight)
    # The zero-filled TMA tail would beat every valid word on row zero.
    h[0].zero_()
    h[0, 0] = -1
    codes[:, 0] = 2
    scales[:, 0].fill_(1)
    h[1].zero_()
    h[1, 0] = torch.nan
    raw = torch.cat([head(block) for block in h.split(15)])
    for shape in ((1,), (7,), (15,), (2, 8), (2, 15), (4, 8), (3, 11), (4, 15)):
        x = h[: math.prod(shape)].view(*shape, H)
        ids, scores = head.topk(x)
        assert ids.dtype == torch.int32 and scores.dtype == torch.bfloat16
        expected_ids, expected = strips(raw[: math.prod(shape)].view(*shape, VOCAB), ids.shape[-2])
        assert torch.equal(ids, expected_ids)
        torch.testing.assert_close(scores, expected, rtol=0, atol=0, equal_nan=True)
    with pytest.raises(ValueError, match="B in 1..4"):
        head.topk(h.view(5, 12, H))


@pytest.mark.usefixtures("seed_torch", "requires_b200", "release_cuda_memory")
@pytest.mark.parametrize(
    "shape, sampled",
    [((15,), False), ((15,), True), ((7,), True), ((1,), True), ((2, 15), False), ((4, 15), True)],
)
def test_head_selector_two_node_replay(shape, sampled):
    steps = shape[-1]
    batch = shape[0] if len(shape) == 2 else 1
    model = selector(VOCAB)
    runner = DraftSelector(model)
    with torch.device("cuda"):
        # Distinct unary scores so topk's unspecified ordering of ties cannot
        # affect the walk. The best word is the last valid word in the ragged tile.
        codes = torch.zeros(VOCAB, H // 2, dtype=torch.uint8)
        scales = torch.ones(VOCAB, H // 16, dtype=torch.float8_e4m3fn)
        words = torch.linspace(0, VOCAB - 1, 16, dtype=torch.long)
        codes[words, 0] = 2
        scales.view(torch.uint8)[words, 0] = (
            torch.arange(1, 17).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        head = VocabHead(NVFP4(codes, scales, torch.tensor(0.0625)))
        h = torch.randn(*shape, H, dtype=torch.bfloat16)
        h[..., 0] = 1
        anchor = torch.zeros(batch, dtype=torch.int64)
        noise = torch.empty(*shape, 16, dtype=torch.float64).exponential_()
        q = torch.full((*shape, VOCAB), torch.nan, dtype=torch.float32)
    sampling = Sampling(temperature=0.7)

    def step():
        partials = head.topk(h)
        if sampled:
            return runner.sample(h, partials, anchor, sampling, noise=noise, q=q)
        return runner.propose(h, partials, anchor), None

    step()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        drafts, probs = step()
    graph.instantiate()
    if torch.cuda.graph_annotations.is_available():
        nodes = graph.get_graph_data()["nodes"]
        assert len(nodes) == 2 and all(n["node_type"] == "kernel" for n in nodes)
        assert max(n["shared_mem_bytes"] for n in nodes) <= SMEM_BYTES
    else:
        assert len(_graph_names(graph)) == 2
    for _ in range(3):
        h.normal_()
        h[..., 0] = 1
        anchor.random_(VOCAB)
        noise.exponential_()
        graph.replay()
        logits = torch.stack(
            [
                head(torch.nn.functional.pad(block, (0, 0, 0, 15 - steps)))[:steps]
                for block in h.view(batch, steps, H)
            ]
        ).view(*shape, VOCAB)
        if sampled:
            assert probs is q
        check_walk(model, h, logits, anchor, drafts, q=probs, noise=noise, sampling=sampling)

    # All vocabulary words tie. Both the cross-strip merge and the greedy
    # transition must prefer the first ID. Tiny FP64 differences decide a race.
    h.zero_()
    noise.fill_(1.0)
    noise[..., 9] -= 1e-12
    graph.replay()
    assert torch.equal(drafts, torch.full_like(drafts, 9 if sampled else 0))
    if sampled:
        assert (q[..., :16] == 1 / 16).all() and not q[..., 16:].any()


@pytest.mark.usefixtures("requires_sm100_or_sm121")
@pytest.mark.parametrize(
    "batch, steps, hidden, rank",
    [
        (1, 1, 64, 32),
        (2, 15, H, 256),
        (3, 4, 320, 48),
        (9, 15, H, 256),
        (11, 15, H, 256),
        (16, 15, H, 256),
    ],
)
def test_independent_batched_walks_from_portable_partials(batch, steps, hidden, rank):
    torch.manual_seed(0)
    vocab = 257
    model = selector(vocab, hidden, rank)
    runner = DraftSelector(model)
    with torch.device("cuda"):
        h = torch.randn(batch, steps, hidden, dtype=torch.bfloat16)
        anchors = torch.arange(batch)
        logits = torch.rand(batch, steps, vocab).argsort(-1).bfloat16().mul_(1 / 32)
        values, ids = logits.topk(16)
        partials = ids.int().unsqueeze(-2), values.unsqueeze(-2)
        noise = torch.empty_like(values, dtype=torch.float64).exponential_()
        q = torch.full_like(logits, torch.nan, dtype=torch.float32)
    sampling = Sampling(temperature=1.25)
    greedy = runner.propose(h, partials, anchors)
    check_walk(model, h, logits, anchors, greedy)
    drafts, dense = runner.sample(h, partials, anchors, sampling, noise=noise, q=q)
    check_walk(model, h, logits, anchors, drafts, q=dense, noise=noise, sampling=sampling)
    expected = dense.clone()
    for grid in (1, 7, runner.ctas):
        runner.ctas = grid
        assert torch.equal(runner.propose(h, partials, anchors), greedy)
        actual, _ = runner.sample(h, partials, anchors, sampling, noise=noise, q=q)
        assert torch.equal(actual, drafts) and torch.equal(q, expected)
    # The first sequence has exactly the same projection and transition tree alone.
    single = tuple(t[0] for t in partials)
    assert torch.equal(runner.propose(h[0], single, anchors[:1]), greedy[0])
    actual, _ = runner.sample(h[0], single, anchors[:1], sampling, noise=noise[0], q=q[0])
    assert torch.equal(actual, drafts[0]) and torch.equal(q[0], expected[0])


@pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")
def test_merge_ragged_tail_strip_boundaries_and_ties():
    torch.manual_seed(7)
    model = selector(VOCAB)
    runner = DraftSelector(model)
    with torch.device("cuda"):
        h = torch.randn(3, H, dtype=torch.bfloat16)
        anchor = torch.tensor([VOCAB - 1])
        noise = torch.empty(3, 16, dtype=torch.float64).exponential_()
        logits = torch.zeros(3, VOCAB, dtype=torch.bfloat16)
        q = torch.empty_like(logits, dtype=torch.float32)
        scores = torch.arange(16, 0, -1).bfloat16() / 8
    sampling = Sampling(temperature=0.9)
    for lists in (2, 7, 152, MAX_LISTS):
        boundary = (TILES // lists) * M
        logits.zero_()
        logits[0, 40:56] = scores.flip(0)
        logits[1, -16:] = scores
        logits[2, boundary - 8 : boundary + 8] = scores.flip(0)
        partials = strips(logits, lists)
        greedy = runner.propose(h, partials, anchor)
        assert torch.equal(greedy, model.propose(h, logits, anchor))
        drafts, _ = runner.sample(h, partials, anchor, sampling, noise=noise, q=q)
        check_walk(model, h, logits, anchor, drafts, q=q, noise=noise, sampling=sampling)

    # Stable (score desc, id asc), not torch.topk's unspecified tie order.
    # Non-finite winners must agree across all lanes and condition later rows.
    logits.zero_()
    logits[:, [3, VOCAB - 1]] = torch.nan
    partials = strips(logits, 7)
    assert (runner.propose(h, partials, anchor) == 3).all()
    noise.fill_(1)
    noise[:, 1] -= 1e-12
    drafts, _ = runner.sample(h, partials, anchor, sampling, noise=noise, q=q)
    assert (drafts == VOCAB - 1).all()
    assert (q[:, [3, VOCAB - 1]] == 0.5).all() and torch.count_nonzero(q) == 6

    # A NaN produced by the bilinear term need not be in shortlist lane 0.
    logits.zero_()
    logits[:, :16] = scores
    model.successor_codebook[11].fill_(torch.nan)
    assert (runner.propose(h, strips(logits, 2), anchor) == 11).all()


@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_selector_rejects_out_of_range_inputs():
    runner = DraftSelector(selector(256))
    with torch.device("cuda"):
        h = torch.zeros(1, H, dtype=torch.bfloat16)
        ids = torch.arange(16, dtype=torch.int32).view(1, 1, 16)
        scores = torch.zeros_like(ids, dtype=torch.bfloat16)
        for bad in (-1, 256, 2**32):
            with pytest.raises(ValueError, match="anchor"):
                runner.propose(h, (ids, scores), torch.tensor([bad]))
        with pytest.raises(ValueError, match="candidate"):
            runner.propose(h, (ids + 256, scores), torch.tensor([0]))
