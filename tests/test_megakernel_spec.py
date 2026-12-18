"""The speculative step (``megakernel.spec.SpecStep``) on a scripted target and drafter: the
device acceptance against a host reference for every accepted count, eager and replayed from a
CUDA graph, and a chat's sampled speculative reply on the host."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from mega_decode.megakernel import chat as chat_module
from mega_decode.megakernel.chat import SYNC_EVERY, CacheFull, Chat
from mega_decode.megakernel.sampling import GREEDY, Sampling, categorical, probabilities
from mega_decode.megakernel.spec import SpecStep, accept_drafts, accept_sampled, rejection_sample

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

    def sample(self, anchor, pos, sampling):
        drafts = self.propose(anchor, pos)
        return drafts, F.one_hot(drafts, VOCAB).float()

    def commit(self, features, positions, last=None):
        last = torch.tensor(positions.numel() - 1, device="cuda") if last is None else last
        rows = torch.arange(positions.numel(), device="cuda") <= last
        self.committed.index_add_(0, positions, rows.long())
        self.last.copy_(features.index_select(0, last.reshape(1))[0, 0, 0])


class HostOps(TorchFunctionMode):
    """Run CUDA-only operators' host stand-ins: a bf16 ``addmm`` or ``bmm`` with an fp32
    ``out_dtype`` runs on fp32 copies of its operands (bf16 is exact in fp32 and the product
    accumulates in fp32 either way), and pinned host buffers are pageable. It places nothing:
    the code under test puts its tensors with its operands."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if kwargs.get("pin_memory"):
            kwargs = {**kwargs, "pin_memory": False}
        if func in (torch.addmm, torch.bmm) and "out_dtype" in kwargs:
            dtype = kwargs.pop("out_dtype")
            args = tuple(arg.to(dtype) for arg in args)
        return func(*args, **kwargs)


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
    # Nucleus mass reaches exactly 0.5 at the first of the tied maxima.
    expected = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    torch.testing.assert_close(probabilities(logits, 1e-320, 1, 0.5), expected)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_disabled_filters_preserve_plain_softmax(temperature):
    logits = torch.tensor([[2.5, -3.75, 0.5], [0.0, 0.5, 1.0]]).T
    expected = (logits / temperature).softmax(-1)
    assert torch.equal(probabilities(logits, temperature), expected)
    assert torch.equal(probabilities(logits, temperature, 999, 1.0), expected)


def test_top_k_keeps_ties_before_top_p_breaks_them_by_id():
    logits = torch.tensor([[2, 4, 2, 1, 2], [2, 1, 2, 2, 4]]).float().log()
    top_k = torch.tensor([[2, 4, 2, 0, 2], [2, 0, 2, 2, 4]]) / 10
    torch.testing.assert_close(probabilities(logits, 1.0, 2), top_k)
    # The first tied ID brings the surviving mass from 0.4 to 0.6. Applying top-p
    # before top-k would need another tied ID since the original mass sums to 11.
    nucleus = torch.tensor([[2, 4, 0, 0, 0], [2, 0, 0, 0, 4]]) / 6
    torch.testing.assert_close(probabilities(logits, 1.0, 2, 0.59), nucleus)


def test_temperature_sets_the_mass_used_for_nucleus_selection():
    logits = torch.tensor([1.0, 16.0, 4.0, 9.0]).log()
    # Temperature 2 takes square roots: the top token now holds only 4/10, not 16/30.
    expected = torch.tensor([0, 4, 0, 3]) / 7
    torch.testing.assert_close(probabilities(logits, 2.0, 0, 0.44), expected)


@pytest.mark.parametrize(
    ("top_k", "top_p", "target", "overlap"),
    [(0, 1.0, [0.1, 0.4, 0.5], 0.3), (2, 0.9, [0, 4 / 9, 5 / 9], 3 / 19)],
    ids=["unfiltered", "different-filtered-supports"],
)
@pytest.mark.parametrize("tiled", [True, False])
def test_rejection_sampling_preserves_target_distribution(top_k, top_p, target, overlap, tiled):
    # Without filters the two replacements must have a 25:45 ratio, not p's 40:50.
    # With filters only token 1 can be accepted: q gives it 3/19, p gives it 4/9.
    p = probabilities(torch.tensor([[0.1, 0.4, 0.5], [0.0, 1.0, 0.0]]).log(), 1, top_k, top_p)
    q = probabilities(torch.tensor([[0.8, 0.15, 0.05]]).log(), 1, top_k, top_p)
    n = 8192
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        drafts = categorical(q.expand(n, 1, -1))
        accepted, tokens = torch.vmap(
            partial(rejection_sample, tiled=tiled), in_dims=(0, None, None), randomness="different"
        )(drafts, q, p)
    assert (tokens[accepted == 1, 1] == 1).all()  # bonus
    # Six standard errors even for the largest binomial variance, p = 0.5.
    atol = 3 / n**0.5
    assert abs(accepted.float().mean() - overlap) < atol
    frequencies = tokens[:, 0].bincount(minlength=3) / n
    torch.testing.assert_close(frequencies, torch.tensor(target), atol=atol, rtol=0)


@pytest.mark.parametrize("tiled", [True, False])
def test_two_conditional_drafts_and_bonus_have_the_correct_joint_mass(tiled):
    # Each row depends on the last token. Enumerate the three possible commit lengths:
    # a common prefix contributes min(p, q), a replacement (p-q)+ and a bonus p.
    p = torch.tensor([[0.75, 0.25], [0.2, 0.8]])
    q = torch.tensor([[0.4, 0.6], [0.6, 0.4]])
    n = 16384
    generator = torch.Generator().manual_seed(21)
    first = torch.multinomial(q[0], n, replacement=True, generator=generator)
    second = torch.multinomial(q[first], 1, generator=generator).flatten()
    drafts = torch.stack([first, second], 1)
    qs = torch.stack([q[0].expand(n, -1), q[first]], 1)
    ps = torch.stack([p[0].expand(n, -1), p[first], p[second]], 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        accepted, tokens = rejection_sample(drafts, qs, ps, tiled=tiled)
    # Encode each emitted prefix followed by an end sentinel (2); ignore any unused rows.
    prefix = torch.where(torch.arange(3) <= accepted[:, None], tokens, 2)
    actual = (prefix @ torch.tensor([9, 3, 1])).bincount(minlength=27).view(3, 3, 3) / n
    common = torch.minimum(p, q)
    residual = (p - q).clamp_min(0)
    expected = torch.zeros_like(actual)
    expected[:2, 2, 2] = residual[0]
    expected[:2, :2, 2] = common[0, :, None] * residual
    expected[:2, :2, :2] = common[0, :, None, None] * common[:, :, None] * p
    assert actual[expected == 0].sum() == 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=3 / n**0.5)


def host_chat(monkeypatch, backend, logits: torch.Tensor, max_len: int) -> Chat:
    """A chat on ``backend`` whose prompts prefill to ``logits``, launching on the host."""
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    chat = Chat.__new__(Chat)
    chat.model = SimpleNamespace(
        backend=backend,
        max_len=max_len,
        stops=set(),
        prefill=lambda ids, start: logits,
        prompt_ids=lambda messages: [1],
        assistant_message=lambda tokens: {"role": "assistant", "content": ""},
    )
    chat.pos, chat.cached, chat.graphs, chat.messages = (
        torch.zeros(1, dtype=torch.int32),
        [],
        {},
        [],
    )
    return chat


@pytest.mark.parametrize("drafts", [None, "uniform", "policy"])
def test_chat_samples_replies_from_the_policys_distribution(monkeypatch, drafts):
    """A terminal reply, through the chat's own decoder and steps, has the target distribution
    under the whole policy (temperature, top-k and top-p each move it), one token a step or
    through ``SpecStep`` whatever the drafter proposes: uniform drafts, half of which the policy
    excludes, or drafts from the policy itself, which the step accepts every time."""
    logits = torch.tensor([0.04, 0.06, 0.2, 0.7]).log()
    steps = []

    class Target:
        tokens = 3

        def __call__(self, tokens, pos):
            steps.append(pos)
            return logits.expand(self.tokens, -1), torch.zeros(self.tokens)

    class Drafter:
        num_drafts = 2

        def propose(self, anchor, pos):
            return torch.zeros(self.num_drafts, dtype=torch.long)

        def sample(self, anchor, pos, sampling):
            q = torch.full((logits.numel(),), 1 / logits.numel())
            if drafts == "policy":
                q = probabilities(logits, *sampling)
            q = q.expand(self.num_drafts, -1)
            return categorical(q), q

        def commit(self, features, positions, last=None):
            pass

    if drafts:
        step = SpecStep(Target(), Drafter())
        backend = SimpleNamespace(
            capturable=False, tokens_per_step=Target.tokens, decode=step, kernels=list
        )
    else:
        backend = SimpleNamespace(capturable=False, step=lambda token, pos: logits, kernels=list)
    n = 4096
    chat = host_chat(monkeypatch, backend, logits, max_len=2 * n)
    policy = Sampling(2.0, 3, 0.8)
    with HostOps(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        tokens = chat.reply("Hi", n, policy, lambda *_: None).tokens
    frequencies = torch.tensor(tokens).bincount(minlength=logits.numel()) / n
    expected = probabilities(logits, *policy)
    # Six standard errors even for the largest binomial variance, p = 0.5.
    torch.testing.assert_close(frequencies, expected, atol=3 / n**0.5, rtol=0)
    if drafts == "policy":  # every step commits all its tokens, but for the last run's
        assert len(steps) < n / Target.tokens + SYNC_EVERY


def test_a_policy_differing_in_one_option_gets_its_own_decoder(monkeypatch):
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    backend = SimpleNamespace(capturable=False, step=lambda token, pos: logits, kernels=list)
    chat = host_chat(monkeypatch, backend, logits, max_len=256)

    def drawn(policy: Sampling) -> set[int]:
        with HostOps():
            return set(chat.generate([1], 64, policy, lambda *_: None).tokens)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        for _ in range(2):  # each policy's decoder, then each again from the cache
            assert drawn(GREEDY) == drawn(Sampling(0.01)) == {3}
            assert drawn(Sampling(1.0)) != {3}, "another temperature"
            assert drawn(Sampling(1.0, 1)) == {3}, "another top-k"
            assert drawn(Sampling(1.0, 0, 0.5)) == {3}, "another top-p"


def test_prepare_builds_the_policys_decoder_without_advancing_the_seed(monkeypatch):
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    backend = SimpleNamespace(capturable=False, step=lambda token, pos: logits, kernels=list)
    chat = host_chat(monkeypatch, backend, logits, max_len=256)
    chat.model.warm_prefill = lambda: logits
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    policy = Sampling(0.7, 3, 0.9)
    with HostOps(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        expected = torch.rand(4)
        torch.random.default_generator.manual_seed(5)
        chat_module.prepare(chat, policy)
        assert torch.equal(torch.rand(4), expected), "warm-up must not consume the seed"
    assert list(chat.graphs) == [policy]


def test_a_reply_is_capped_by_the_request_or_by_the_room_left(monkeypatch):
    logits = torch.tensor([0.0, 0.0, 0.0, 9.0])
    backend = SimpleNamespace(capturable=False, step=lambda token, pos: logits, kernels=list)
    chat = host_chat(monkeypatch, backend, logits, max_len=256)
    room = chat.room([1])
    with HostOps():
        assert len(chat.reply("Hi", 5, GREEDY, lambda *_: None).tokens) == 5
        assert len(chat.generate([1], None, GREEDY, lambda *_: None).tokens) == room
        for cap in (0, room + 1):
            with pytest.raises(CacheFull):
                chat.generate([1], cap, GREEDY, lambda *_: None)


def test_sampling_needs_a_drafter_that_samples():
    class Drafter:
        num_drafts = 2

        def propose(self, anchor, pos):
            return torch.zeros(self.num_drafts, dtype=torch.long)

    class Target:
        tokens = 3

        def __call__(self, tokens, pos):
            return torch.zeros(self.tokens, 4), torch.zeros(self.tokens)

    step = SpecStep(Target(), Drafter())
    token, pos, out = torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.zeros(3)
    with pytest.raises(ValueError, match="greedily only"):
        step(token, pos, out, Sampling(1.0))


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

    sampling = Sampling(temperature)

    def decode(token, pos, out):
        step(token, pos, out, sampling)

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
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_fused_target_is_only_used_for_greedy(temperature):
    class Target(ScriptedTarget):
        def __call__(self, tokens, pos):
            assert temperature > 0, "greedy verification must not materialize logits"
            return super().__call__(tokens, pos)

        def greedy(self, tokens, pos):
            assert temperature == 0
            positions = pos + torch.arange(self.tokens, device=pos.device)
            return target_next(tokens, positions), positions.view(-1, 1, 1).float()

    target = Target(4)
    drafter = ScriptedDrafter(4, [2], 64)
    step = SpecStep(target, drafter, compile_accept=True, greedy_target=target.greedy)
    token = torch.tensor([11], device="cuda")
    pos = torch.tensor([40], device="cuda", dtype=torch.int32)
    out = token.new_empty(5)
    step(token, pos, out, Sampling(temperature))
    _, expected = reference_steps(11, 40, [2], 1)
    assert out[:4].tolist() == [3, *expected]
    assert (token.item(), pos.item(), drafter.last.item()) == (expected[-1], 43, 43)


@pytest.mark.parametrize("sampled", [False, True])
def test_independent_commit_lengths(sampled):
    # One-hot draws pin every acceptance decision, including the all-accepted bonus.
    verified = torch.tensor([[8, 9, 10], [2, 7, 6], [3, 4, 5]])
    drafts = torch.tensor([[1, 7], [2, 5], [3, 4]])
    logits = F.one_hot(verified, 11).float()
    token = torch.zeros(3, dtype=torch.long)
    pos = torch.tensor([4, 31, 19], dtype=torch.int32)
    out = token.new_empty(3, 4)
    if sampled:
        q = F.one_hot(drafts, 11).float()
        last = accept_sampled(logits, drafts, q, token, pos, out, Sampling(1, 1))
    else:
        last = accept_drafts(
            drafts, token, pos, out, torch.arange(1, 4), logits=logits, split=True
        )
    assert last.tolist() == [0, 1, 2]
    assert token.tolist() == [8, 7, 5]
    assert pos.tolist() == [5, 33, 22]
    assert [row[1 : 1 + row[0]] for row in out.tolist()] == [[8], [2, 7], [3, 4, 5]]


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
    accept(verified[:-1], token, pos, out, offsets, logits=logits, split=True)
    assert out.tolist() == [4, 3, 600, 1026, 0]
    assert (token.item(), pos.item()) == (0, 4)


@needs_cuda
def test_sampling_replays_draw_fresh_tokens():
    # Top-k keeps 64 tied maxima, then top-p keeps the first 32. Matching proposals
    # and target accept every draft, and the bonus must use the same filters.
    logits = (torch.arange(VOCAB, device="cuda") < 64).float()

    class Target:
        tokens = 4

        def __call__(self, tokens, pos):
            return logits.expand(4, -1), tokens

    class Drafter:
        num_drafts = 3

        def commit(self, features, positions, last=None):
            pass

        def sample(self, anchor, pos, sampling):
            q = probabilities(logits.expand(3, -1), *sampling)
            return categorical(q), q

    step = SpecStep(Target(), Drafter())
    token = torch.zeros(1, device="cuda", dtype=torch.long)
    pos = torch.zeros_like(token)
    rows = torch.empty(4, 5, device="cuda", dtype=torch.long)

    sampling = Sampling(1.0, 20, 0.5)

    def decode(token, pos, out):
        step(token, pos, out, sampling)

    run = step_runner(decode, token, pos, rows, True, pos.zero_)
    with torch.random.fork_rng(devices=[token.device]):
        torch.cuda.manual_seed(41)
        run()
        first = rows.clone()
        run()
        assert pos.item() == 32
        assert first[:, 1:].max() < 32 and rows[:, 1:].max() < 32
        assert (first[:, 1:] != rows[:, 1:]).any(dim=0).all()
        # Replaying after reseeding reproduces both the drafts and the bonus.
        torch.cuda.manual_seed(41)
        run()
        assert torch.equal(rows, first)
