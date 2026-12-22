"""Best-first DFlash-2 proposals against a host priority queue."""

from heapq import heappop, heappush

import pytest
import torch

from mega_decode.glimmer.dims import H
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dflash import CandidateSelector
from mega_decode.megakernel.draft_selector import DraftSelector

from .test_glimmer_layer import _graph_names


def reference(scores: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = scores.double() / 1.5
    # Give permutations exactly the same normalizer, even on a tied frontier.
    normalizer = logits.sort().values.logsumexp(-1, keepdim=True)
    costs = (normalizer - logits).tolist()
    tokens = ids.tolist()
    queue = []
    chosen = set()
    drafts = []
    paths = [[0]]
    cost, pred = 0.0, 0
    for node in range(1, 16):
        row = len(paths[-1]) - 1
        for slot, extra in enumerate(costs[row][pred]):
            heappush(queue, (cost + extra, node - 1, slot, tokens[row][slot]))
        while True:
            cost, parent, pred, token = heappop(queue)
            if (parent, token) not in chosen:
                break
        chosen.add((parent, token))
        drafts.append(token)
        paths.append([*paths[parent], node])
    packed = [p + [0] * (16 - len(p)) + [len(p) - 1] for p in paths]
    return torch.tensor(drafts), torch.tensor(packed, dtype=torch.int32)


def branching() -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.zeros(15, 16, 16)
    scores[0, 0] = -1000
    scores[0, 0, [3, 5, 7]] = torch.tensor([0.6, 0.3, 0.1]).log()
    scores[1, 3] = -1000
    scores[1, 3, [4, 6]] = torch.tensor([0.55, 0.45]).log()
    ids = torch.arange(240).reshape(15, 16)
    return (1.5 * scores).bfloat16(), ids


def test_reference_orders_by_path_mass():
    # .60, .33, .30, .27, .10: the two children of row 1 straddle a root child.
    drafts, paths = reference(*branching())
    assert drafts[:5].tolist() == [3, 20, 5, 22, 7]
    assert paths[:6, :3].tolist() == [
        [0, 0, 0],
        [0, 1, 0],
        [0, 1, 2],
        [0, 3, 0],
        [0, 1, 4],
        [0, 5, 0],
    ]
    assert paths[:6, 16].tolist() == [0, 1, 2, 1, 2, 1]


def test_tree_replay_matches_reference(requires_sm100_or_sm121):
    device = current_device()
    # One-hot predecessor codes and an all-ones projection let us prescribe
    # the exact pair scores via the successor codes, including tied logits.
    with torch.device(device):
        model = CandidateSelector(
            torch.eye(16, 64, dtype=torch.bfloat16),
            torch.eye(16, dtype=torch.bfloat16).repeat(16, 1),
            torch.zeros(256, 16, dtype=torch.bfloat16),
            16,
        )
        h = torch.ones(15, 64, dtype=torch.bfloat16)
        anchor = torch.tensor([240])
        device_ids = torch.zeros(15, 1, 16, dtype=torch.int32)
        unary = torch.zeros_like(device_ids, dtype=torch.bfloat16)
    runner = DraftSelector(model)
    with pytest.raises(ValueError, match="anchor"):
        runner.tree(h, (device_ids, unary), anchor + 16)
    with pytest.raises(ValueError, match="candidate"):
        runner.tree(h, (device_ids + 256, unary), anchor)
    with pytest.raises(ValueError, match="one block"):
        runner.tree(h[:-1], (device_ids[:-1], unary[:-1]), anchor)
    with pytest.raises(ValueError, match="one block"):
        runner.tree(h[None], (device_ids[None], unary[None]), anchor)

    compile_fn, op, arch = runner.tree_kernel()
    assert runner.tree_kernel() not in runner.kernels()
    compile_fn(op, arch)
    runner.tree(h, (device_ids, unary), anchor)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        drafts, paths = runner.tree(h, (device_ids, unary), anchor)
    graph.instantiate()
    (name,) = _graph_names(graph)
    assert op.get_name() in name
    assert drafts.is_contiguous() and paths.is_contiguous()

    def check(scores: torch.Tensor, ids: torch.Tensor) -> None:
        device_ids[:, 0].copy_(ids)
        model.successor_codebook[:240].view(15, 16, 16).copy_(scores.transpose(1, 2))
        drafts.fill_(-1)
        paths.fill_(-1)
        graph.replay()
        torch.testing.assert_close((drafts.cpu(), paths.cpu()), reference(scores, ids))

    scores, ids = branching()
    check(scores, ids)
    # Equal-mass branches: the earlier parent's larger slot wins. Within
    # either parent, the earlier of two tied slots wins.
    scores.fill_(-10)
    scores[0, 0, [2, 15]] = 1
    scores[1, 2, [9, 13]] = 3
    scores[1, 15, [0, 4]] = 3
    check(scores, ids)
    ties = torch.zeros_like(scores)
    check(ties, ids.flip(1))
    check(ties, ids % 2)  # Duplicates are forbidden only among siblings.
    check(ties, ids // 16)  # One unique candidate per depth forces the full 15-deep chain.
    gen = torch.Generator().manual_seed(123)
    for scale in (1, 3, 6):
        scores = (torch.randn(scores.shape, generator=gen) * scale).bfloat16()
        check(scores, ids)

    # NaN and +inf share the mass, with NaN first in the merged shortlist.
    # All -inf below the root is a uniform tie, so the first parent expands.
    model.successor_codebook.zero_()
    device_ids[:, 0].copy_(ids)
    unary.fill_(-torch.inf)
    unary[0, 0, [1, 3]] = torch.inf
    unary[0, 0, 9] = torch.nan
    graph.replay()
    assert drafts.tolist() == [9, 1, 3, *range(16, 28)]
    assert paths[:, 16].tolist() == [0, 1, 1, 1] + [2] * 12
    assert paths[4:, 1].tolist() == [1] * 12


def test_tree_from_candidate_values(requires_sm100_or_sm121):
    device = current_device()
    gen = torch.Generator().manual_seed(17)

    def dyadic(*shape: int) -> torch.Tensor:
        return torch.randint(-4, 5, shape, generator=gen).bfloat16().div_(8).to(device)

    # Dyadic inputs keep both dot products exact across reduction orders.
    vocab = 152 * 64
    model = CandidateSelector(dyadic(256, H), dyadic(vocab, 256), dyadic(vocab, 256), 16)
    runner = DraftSelector(model)
    h = dyadic(15, H)
    anchor = torch.tensor([vocab - 1], device=device)
    logits = torch.randn(15, vocab, generator=gen).bfloat16().to(device)
    for lists in (1, 152):
        strip = vocab // lists
        values, ids = logits.view(15, lists, strip).topk(16)
        ids = ids.int() + torch.arange(lists, device=device, dtype=torch.int32)[:, None] * strip
        drafts, paths = runner.tree(h, (ids, values), anchor)

        order = values.flatten(1).argsort(dim=1, descending=True, stable=True)[:, :16]
        unary = values.flatten(1).gather(1, order).float()
        merged = ids.flatten(1).gather(1, order).long()
        scores = model.pair_scores(h, unary, merged, anchor)
        expected = reference(scores.cpu(), merged.cpu())
        torch.testing.assert_close((drafts.cpu(), paths.cpu()), expected)
