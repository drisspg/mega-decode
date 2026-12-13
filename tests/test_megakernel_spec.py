"""The speculative step (``megakernel.spec.SpecStep``) on a scripted target and drafter: the
device acceptance against a host reference for every accepted count, eager and replayed from a
CUDA graph, and ``prefill_blocks`` committing each prompt position."""

import pytest
import torch
import torch.nn.functional as F

from mega_decode.megakernel.spec import (
    SpecStep,
    accept_drafts,
    categorical,
    prefill_blocks,
    probabilities,
    rejection_sample,
)

needs_cuda = pytest.mark.usefixtures("requires_cuda")

VOCAB = 97


def target_next(tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The scripted target's greedy next token after ``tokens`` at ``positions``."""
    return (tokens * 5 + positions * 3 + 1) % VOCAB


class ScriptedTarget:
    """A ``TargetBlock`` whose argmax is ``target_next`` and whose features hold each row's
    position."""

    def __init__(self, tokens: int):
        self.tokens = tokens

    def __call__(self, tokens, pos):
        positions = pos.reshape(1).long() + torch.arange(self.tokens, device="cuda")
        logits = F.one_hot(target_next(tokens, positions), VOCAB).float().log()
        return logits, positions.view(-1, 1, 1).expand(-1, 4, 2).float()


class ScriptedDrafter:
    """A ``DraftModel`` whose proposal ``i`` is accepted up to ``schedule[i]`` drafts (cyclic):
    it drafts ``target_next``'s chain and perturbs that draft. Counts how often each position is
    committed and records the features of the most recent committed row."""

    def __init__(self, tokens: int, schedule: list[int], max_len: int):
        self.num_drafts = tokens - 1
        self.schedule = torch.tensor(schedule, device="cuda")
        self.calls = torch.zeros((), device="cuda", dtype=torch.long)
        self.committed = torch.zeros(max_len, device="cuda", dtype=torch.long)
        self.last = torch.zeros((), device="cuda")

    def propose(self, anchor, pos):
        accept = self.schedule.index_select(0, (self.calls % self.schedule.numel()).reshape(1))
        self.calls += 1
        drafts, token = [], anchor.reshape(1)
        for i in range(self.num_drafts):
            token = target_next(token, pos.reshape(1).long() + i)
            token = torch.where(accept == i, (token + 1) % VOCAB, token)
            drafts.append(token)
        return torch.cat(drafts)

    def sample(self, anchor, pos, temperature):
        drafts = self.propose(anchor, pos)
        return drafts, F.one_hot(drafts, VOCAB).float()

    def commit(self, features, positions, last=None):
        last = torch.tensor(positions.numel() - 1, device="cuda") if last is None else last
        rows = torch.arange(positions.numel(), device="cuda") <= last
        self.committed.index_add_(0, positions, rows.long())
        self.last.copy_(features.index_select(0, last.reshape(1))[0, 0, 0])


def reference_steps(anchor: int, pos: int, schedule: list[int], steps: int):
    """Host reference of ``steps`` speculative steps from ``anchor`` at ``pos + 1``: the counts
    and the committed tokens, the greedy chain of ``target_next``."""
    counts = [schedule[i % len(schedule)] + 1 for i in range(steps)]
    tokens = [anchor]
    for _ in range(sum(counts)):
        tokens.append((tokens[-1] * 5 + (pos + len(tokens)) * 3 + 1) % VOCAB)
    return counts, tokens[1:]


def step_runner(step, token, pos, rows: torch.Tensor, graph: bool, reset):
    """A callable running one ``step`` per row of ``rows``: eagerly, or replaying a CUDA graph of
    them captured after a warm-up, after which ``reset()`` restores the state it advanced."""

    def run():
        for row in rows:
            step(token, pos, row)

    if not graph:
        return run
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        run()
    reset()
    return cuda_graph.replay


def test_tiny_temperature_keeps_tied_maxima():
    logits = torch.tensor([[1.0, 2.0, 2.0], [1.0, 0.0, 1.0]])
    expected = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    torch.testing.assert_close(probabilities(logits, 1e-39), expected)


def test_rejection_sampling_preserves_target_distribution():
    # The two distributions overlap on 30% of their mass. On rejection the two
    # possible replacement tokens must be drawn in a 25:45 ratio, not from p.
    p = torch.tensor([[0.10, 0.40, 0.50], [0.0, 1.0, 0.0]])
    q = torch.tensor([[0.80, 0.15, 0.05]])
    n = 8192
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        drafts = categorical(q.expand(n, 1, -1))
        accepted, tokens = torch.vmap(
            rejection_sample, in_dims=(0, None, None), randomness="different"
        )(drafts, q, p)
    assert (tokens[accepted == 1, 1] == 1).all()  # bonus
    # Six standard errors even for the largest binomial variance, p = 0.5.
    atol = 3 / n**0.5
    assert abs(accepted.float().mean() - 0.30) < atol
    torch.testing.assert_close(tokens[:, 0].bincount(minlength=3) / n, p[0], atol=atol, rtol=0)


@needs_cuda
@pytest.mark.parametrize(
    ("graph", "temperature", "compile_accept"),
    [(False, 0, False), (False, 1, False), (True, 0, False), (True, 1, False), (True, 0, True)],
    ids=["eager-greedy", "eager-sampled", "graph-greedy", "graph-sampled", "compiled-graph"],
)
@torch.no_grad()
def test_device_accept_matches_host_reference(graph, temperature, compile_accept):
    """Every accepted count 0 .. k - 1: each step reports its count and the committed tokens
    (the target's greedy chain), advances the position by the count, leaves the bonus as the
    anchor and commits each fed position once, the most recent one as the drafter's context."""
    tokens = 4
    schedule = list(range(tokens))[::-1]
    steps, start_pos, anchor = 2 * tokens, 40, 11
    drafter = ScriptedDrafter(tokens, schedule, max_len=256)
    step = SpecStep(ScriptedTarget(tokens), drafter, compile_accept=compile_accept)
    token = torch.tensor([anchor], device="cuda")
    pos = torch.tensor([start_pos], device="cuda", dtype=torch.int32)
    rows = torch.zeros(steps, 1 + tokens, device="cuda", dtype=torch.long)

    def reset():
        token.fill_(anchor)
        pos.fill_(start_pos)
        drafter.calls.zero_()
        drafter.committed.zero_()

    def decode(token, pos, out):
        step(token, pos, out, temperature)

    step_runner(decode, token, pos, rows, graph, reset)()
    counts, expected = reference_steps(anchor, start_pos, schedule, steps)
    got = rows.tolist()
    assert [row[0] for row in got] == counts
    assert [t for count, *row in got for t in row[:count]] == expected
    assert pos.item() == start_pos + sum(counts)
    assert token.item() == expected[-1]
    fed = range(start_pos + 1, start_pos + 1 + sum(counts))
    committed = drafter.committed.nonzero().flatten().tolist()
    assert committed == list(fed) and drafter.committed.max().item() == 1
    assert drafter.last.item() == fed[-1]


@needs_cuda
def test_chunked_verify_argmax_ties_padding_and_nans():
    logits = torch.full((4, 1027), -torch.inf, device="cuda")
    logits[0, [3, 511, 512]] = 1  # equal winners in the same and adjacent chunks
    logits[1, [600, 1024]] = torch.nan  # first NaN wins, even over +inf
    logits[1, 4] = torch.inf
    logits[2, -1] = -3  # winner in the ragged final chunk; last row is all -inf
    verified = logits.argmax(-1)
    token = torch.zeros(1, dtype=torch.long, device="cuda")
    pos = token.int().clone()
    out = torch.empty(5, dtype=torch.long, device="cuda")
    offsets = torch.arange(1, 5, device="cuda")
    accept = torch.compile(accept_drafts, fullgraph=True)
    accept(logits, verified[:-1], token, pos, out, offsets, split=True)
    assert out.tolist() == [4, 3, 600, 1026, 0]
    assert (token.item(), pos.item()) == (0, 4)


@needs_cuda
def test_sampling_replays_draw_fresh_tokens():
    # Matching uniform proposals and target: all drafts accepted, bonus sampled too.
    class UniformTarget:
        tokens = 4

        def __call__(self, tokens, pos):
            return torch.zeros(4, VOCAB, device="cuda"), tokens

    class UniformDrafter:
        num_drafts = 3

        def sample(self, anchor, pos, temperature):
            q = torch.full((3, VOCAB), 1 / VOCAB, device="cuda")
            return categorical(q), q

        def commit(self, features, positions, last=None):
            pass

    step = SpecStep(UniformTarget(), UniformDrafter())
    token = torch.zeros(1, device="cuda", dtype=torch.long)
    pos = torch.zeros_like(token)
    rows = torch.empty(4, 5, device="cuda", dtype=torch.long)

    def decode(token, pos, out):
        step(token, pos, out, 1.0)

    run = step_runner(decode, token, pos, rows, True, pos.zero_)
    run()
    first = rows.clone()
    run()
    assert pos.item() == 32
    assert (first[:, 1:] != rows[:, 1:]).any(dim=0).all()


@needs_cuda
@pytest.mark.parametrize("prompt", [3, 4, 8, 9])
@pytest.mark.parametrize("skip_logits", [False, True])
@torch.no_grad()
def test_prefill_blocks_commits_each_prompt_position(prompt, skip_logits):
    """Blocks of 4 over prompts shorter than and past a block (padded last block):
    the last token's logits, each prompt position committed once and none past it, and the last
    one as the drafter's context."""
    start, tokens = 30, 4
    drafter = ScriptedDrafter(tokens, [0], max_len=64)
    ids = torch.arange(7, 7 + prompt, device="cuda")
    target = ScriptedTarget(tokens)
    contexts = []

    def features_only(block, pos):
        contexts.append(block)
        return target(block, pos)[1]

    logits = prefill_blocks(
        target, drafter, ids, start, features_only=features_only if skip_logits else None
    )
    assert len(contexts) == ((prompt - 1) // tokens if skip_logits else 0)
    last = start + prompt - 1
    assert logits.argmax().item() == target_next(ids[-1], torch.tensor(last)).item()
    committed = drafter.committed.nonzero().flatten().tolist()
    assert committed == list(range(start, last + 1)) and drafter.committed.max().item() == 1
    assert drafter.last.item() == last
