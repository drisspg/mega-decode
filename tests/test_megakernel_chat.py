"""Cache recovery, launch epoch reservation and streamed decode across merged chat paths."""

import os
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import typer

from mega_decode.megakernel import chat as chat_module
from mega_decode.megakernel import sampling as sampling_module
from mega_decode.megakernel.chat import SYNC_EVERY, Chat, Sampling

needs_cuda = pytest.mark.usefixtures("requires_cuda")
VOCAB, STOP = 64, 63


class CountingBackend:
    """Capturable: the next token is ``(pos + 1) % STOP`` until position ``stop_at``, then STOP.
    ``stop_at`` is a device tensor, so changing it in place reaches captured graphs."""

    capturable = True

    def __init__(self, stop_at: int):
        self.stop_at = torch.tensor(stop_at, device="cuda")

    def kernels(self):
        return []

    def step(self, token, pos):
        nxt = torch.where(pos >= self.stop_at, STOP, (pos.long() + 1) % STOP)
        return F.one_hot(nxt.long(), VOCAB)[0].float()


class FakeModel:
    device = torch.device("cuda")

    def __init__(self, stop_at: int):
        self.backend = CountingBackend(stop_at)
        self.label, self.max_len, self.stops = "fake", 1024, {STOP}
        self.prefills: list[tuple[int, int]] = []  # (start, count)

    def prompt_ids(self, messages):
        ids = []
        for message in messages:
            ids += [1, 2, 3] if message["role"] == "user" else message["ids"]
        return ids

    def prefill(self, ids, start):
        self.prefills.append((start, len(ids)))
        last = start + len(ids) - 1
        return F.one_hot(torch.tensor((last + 1) % STOP, device="cuda"), VOCAB).float()

    def assistant_message(self, ids):
        return {"role": "assistant", "ids": list(ids)}


@pytest.mark.parametrize("preset", [None, "0"])
def test_quiet_libraries_pins_fp_fusion_and_hides_linear_tma_reports(monkeypatch, preset):
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "unset")  # records the original for undo
    if preset is None:
        monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION")
    else:
        monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", preset)
    unverified = "warpdrive: TMA check could not verify channel(s) ['k'] (no error raised; see "
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        chat_module.quiet_libraries()
        warnings.warn(
            f"{unverified}describe()): k: unverified (bytes of k[i] acquire at gdn_tinv.py:270)"
        )
        warnings.warn(
            f"{unverified}describe()): k: unverified (bytes of k[i] acquire at kernel.py:12)"
        )
    assert [str(w.message).endswith("kernel.py:12)") for w in record] == [True]
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == (preset or "1")


def test_decode_graph_follows_the_resident_position(monkeypatch, cuda_on_cpu):
    """The decode buffers, warm-up and capture use the device holding ``Chat.pos``, not the
    model's device specifier, which an index-less "cuda" would resolve again on each call. That
    device is made current, over another, through warm-up and capture, both on a side stream
    there."""
    current, on_stream, seen = ["another"], [False], []

    @contextmanager
    def select(device):
        previous, current[0] = current[0], device
        yield
        current[0] = previous

    class Stream:
        def __init__(self, device, role="side"):
            self.device, self.role = device, role

        def wait_stream(self, other):
            seen.append(("wait", self.role, other.role, self.device))

    @contextmanager
    def side_stream(stream):
        on_stream[0] = stream
        yield
        on_stream[0] = False

    class Graph:
        replay = None

    @contextmanager
    def capture(graph, *, stream):
        seen.append(("graph", current[0], stream.device))
        yield
        seen.append(("end", current[0], stream.device))

    def step(token, pos):
        seen.append(("step", current[0], bool(on_stream[0])))
        return torch.zeros(VOCAB, device=pos.device)

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: Stream(current[0] if device is None else device, "current"),
    )
    monkeypatch.setattr(torch.cuda, "stream", side_stream)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    backend = SimpleNamespace(capturable=True, step=step)
    chat = Chat(SimpleNamespace(device=torch.device("cuda"), backend=backend, max_len=1024))
    chat.decoder(Sampling())
    resident = chat.pos.device
    assert cuda_on_cpu.requested == [torch.device("cuda")]  # Chat.pos alone
    # The side stream waits for the current one, warms up, is waited on, then captures.
    order = [event for i, event in enumerate(seen) if i == 0 or event != seen[i - 1]]
    assert order == [
        ("wait", "side", "current", resident),
        ("step", resident, True),
        ("wait", "current", "side", resident),
        ("graph", resident, resident),
        ("step", resident, False),  # torch.cuda.graph selects its stream itself
        ("end", resident, resident),
    ]
    assert current == ["another"]


def test_sliding_continuation_advances_by_commits_not_verifier_width(monkeypatch, cuda_on_cpu):
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    reservations = []

    def prefill(ids, start):
        assert reservations[-1] == (start, start + len(ids))
        return torch.tensor([1.0])

    def decode(token, pos, row, sampling):
        # Verify three rows, but commit only one token per step.
        pos.add_(1)
        row[0] = 1
        row[1] = token.add_(1)[0]

    backend = SimpleNamespace(
        capturable=False, tokens_per_step=3, max_replay_steps=2, decode=decode, kernels=list
    )
    model = SimpleNamespace(
        device="cpu", backend=backend, prefill=prefill, prefill_chunk=3, max_len=32, stops=set()
    )
    chat = Chat(model)
    chat.cached = [1]
    reply = chat.generate(
        [1, 2, 3, 4, 5, 6],
        4,
        Sampling(),
        lambda *_: None,
        reserve=lambda start, end: reservations.append((start, end)),
    )
    assert reply.prompt_tokens == 5 and reply.tokens == [0, 1, 2, 3]
    assert reservations == [(1, 4), (4, 6), (6, 12), (8, 14)]


def test_failed_incremental_prefill_invalidates_prefix():
    chat = Chat.__new__(Chat)
    chat.cached = [1, 2]
    starts = []

    def prefill(ids, start):
        starts.append(start)
        if len(starts) == 1:
            raise RuntimeError("failed after writing rings")
        return torch.zeros(1)

    chat.model = SimpleNamespace(backend=None, prefill=prefill)
    with pytest.raises(RuntimeError, match="rings"):
        chat.prefill([1, 2, 3])
    _, count = chat.prefill([1, 2, 3])
    assert starts == [2, 0] and count == 3


@pytest.mark.parametrize(
    "sampling",
    [
        Sampling(top_k=-2),
        Sampling(top_p=float("nan")),
        Sampling(temperature=True),
        Sampling(top_k=True),
        Sampling(top_p=True),
        Sampling(temperature=float("inf")),
    ],
)
@pytest.mark.parametrize("entry", ["generate", "decoder", "prepare"])
def test_invalid_sampling_fails_before_work(sampling, entry):
    class NoWork:
        """A model that fails the test on any use: validation must come first."""

        def __getattr__(self, name):
            pytest.fail(f"used the model's {name} before rejecting {sampling}")

    chat = Chat.__new__(Chat)
    chat.model, chat.graphs = NoWork(), {}
    with pytest.raises(typer.BadParameter, match="--(temperature|top-)"):
        if entry == "generate":
            chat.generate([1], 1, sampling, lambda *_: None)
        elif entry == "decoder":
            chat.decoder(sampling)
        else:
            chat_module.prepare(chat, sampling)


@needs_cuda
@pytest.mark.parametrize("failure", [None, "prefill", "interrupt"])
def test_independent_prefill_overlaps_compile_and_joins_before_capture(monkeypatch, failure):
    model = FakeModel(stop_at=12)
    chat = Chat(model)
    chat.cached = [1]
    stream = torch.cuda.Stream(device=chat.pos.device)
    allocation = ContextVar("allocation")
    allocation.set(object())
    owner = allocation.get()
    compiling, warming, finished = Event(), Event(), Event()

    def compile_kernels(calls):
        assert warming.wait(timeout=10)
        compiling.set()
        if failure == "interrupt":
            raise KeyboardInterrupt

    def warm():
        warming.set()
        assert compiling.wait(timeout=10)
        assert torch.cuda.current_stream(chat.pos.device) == stream
        assert allocation.get() is owner
        if failure == "prefill":
            raise RuntimeError("prefill failed")
        logits = model.prefill([1, 2], 0)
        finished.set()
        return logits

    monkeypatch.setattr(chat_module, "compile_kernels", compile_kernels)
    model.independent_prefill = True
    model.warm_prefill = warm
    with torch.cuda.stream(stream):
        if failure == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                chat_module.prepare(chat, Sampling())
            assert finished.is_set() and not chat.graphs
        elif failure == "prefill":
            with pytest.raises(RuntimeError, match="prefill failed"):
                chat_module.prepare(chat, Sampling())
            assert not chat.graphs
        else:
            chat_module.prepare(chat, Sampling())
            assert model.prefills == [(0, 2)] and Sampling() in chat.graphs
    assert not chat.cached


def test_sampling_is_immutable_and_accepts_numpy_float64():
    sampling = Sampling(np.float64(0.7), 3, np.float64(0.8))
    normalized = chat_module.check_sampling(sampling)
    assert normalized == sampling == (0.7, 3, 0.8)
    assert type(normalized.temperature) is type(normalized.top_p) is float
    with pytest.raises(AttributeError):
        sampling.top_k = 4


def test_low_temperature_samples_only_maxima():
    assert chat_module.sample(torch.tensor([1.0, 2.0]), Sampling(1e-39)).item() == 1


def test_positive_temperature_draws_from_the_policys_distribution(monkeypatch):
    """The sampled token is the draw, made from the tempered, filtered distribution: not the
    argmax."""
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    weights = []

    def draw(row):
        weights.append(row)
        return torch.tensor(1)

    monkeypatch.setattr(sampling_module, "categorical", draw)
    assert chat_module.sample(logits, Sampling(0.5, 3, 0.9)).tolist() == [1]
    torch.testing.assert_close(weights, [sampling_module.probabilities(logits, 0.5, 3, 0.9)])


@needs_cuda
def test_scheduled_first_top_k_token_reuses_the_warm_draw():
    """Above 512 words a top-k draw is compiled. prepare warms it, and the scheduler, which
    runs under no_grad, draws each request's first token with it without compiling."""
    logits = torch.randn(4099, device="cuda")  # a vocabulary no other test compiles
    sampling = Sampling(0.8, 40)
    chat = Chat.__new__(Chat)
    chat.model = SimpleNamespace(
        backend=SimpleNamespace(kernels=list), warm_prefill=lambda: logits
    )
    chat.decoder = lambda sampling: None
    chat.pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    chat_module.prepare(chat, sampling)
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    with torch.no_grad(), torch._dynamo.config.patch(error_on_recompile=True):
        assert 0 <= chat_module.sample(logits, sampling).item() < len(logits)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs


@needs_cuda
def test_stop_incremental_prefill_and_graph_rebuild():
    model = FakeModel(stop_at=12)
    chat = Chat(model)
    turn = chat.reply("hi", None, Sampling(), lambda *_: None)
    # Prompt positions 0-2; the prefill samples 3, then steps feed 3, 4, ... until the stop.
    assert turn.tokens == list(range(3, 13))
    assert model.prefills == [(0, 3)]

    model.backend.stop_at.fill_(20)
    turn = chat.reply("again", None, Sampling(), lambda *_: None)
    assert model.prefills[-1] == (13, 3), "same graph: only the new prompt is prefilled"
    assert turn.tokens == list(range(16, 21))

    chat.reply(
        "hot", 3, Sampling(0.5), lambda *_: None
    )  # a new graph: warm-up ran at positions 1-8
    assert model.prefills[-1][0] == 0, "the cached prefix must be rebuilt after warm-up"


@needs_cuda
def test_filtered_policies_at_same_temperature_have_independent_seeded_graphs():
    model = FakeModel(stop_at=1000)
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0], device="cuda")
    model.backend.step = lambda token, pos: logits
    model.prefill = lambda ids, start: logits
    model.stops = set()
    chat = Chat(model)
    top_one = Sampling(1.0, 1, 1.0)
    nucleus = Sampling(np.float64(1.0), 0, np.float64(0.8))

    def generate(sampling):
        chat.restart()
        torch.manual_seed(43)
        return chat.generate([0], 64, sampling, lambda *_: None).tokens

    assert generate(top_one) == [3] * 64
    sampled = generate(nucleus)
    assert set(sampled) == {2, 3}, "the second policy must not reuse top-k=1's graph"
    assert generate(top_one) == [3] * 64
    assert generate(nucleus) == sampled, "lazy capture and warmed replay preserve the seed"


class SpecCountingBackend(CountingBackend):
    """``CountingBackend``'s tokens committed by a multi-token step: ``counts[i]`` tokens at
    call ``i`` (cyclic), recording the positions each call writes (``tokens_per_step`` of them)."""

    tokens_per_step = 3  # does not divide SYNC_EVERY: runs of SYNC_EVERY // 3 steps

    def __init__(self, stop_at: int, counts: list[int]):
        super().__init__(stop_at)
        self.counts = torch.tensor(counts, device="cuda")
        self.calls = torch.zeros((), device="cuda", dtype=torch.long)
        self.written = torch.zeros(1024, device="cuda", dtype=torch.bool)

    def decode(self, token, pos, out, sampling):
        self.sampling = sampling
        count = self.counts.index_select(0, (self.calls % self.counts.numel()).reshape(1))[0]
        self.calls += 1
        fed = pos.long() + 1 + torch.arange(self.tokens_per_step, device="cuda")
        self.written[fed] = True
        nxt = torch.where(fed >= self.stop_at, STOP, (fed + 1) % STOP)
        out[0].copy_(count)
        out[1:].copy_(nxt)
        token.copy_(nxt.gather(0, count.reshape(1) - 1))
        pos.add_(count)


@needs_cuda
def test_wide_verify_step_reserves_the_entire_block():
    model = FakeModel(stop_at=STOP)
    model.backend = backend = SpecCountingBackend(STOP, [1])
    backend.tokens_per_step = 16
    model.max_len = 32
    chat = Chat(model)
    prompt = [1, 2, 3]
    cap = chat.room(prompt)
    turn = chat.generate(prompt, cap, Sampling(), lambda *_: None)
    assert turn.tokens == list(range(3, 3 + cap))
    assert backend.written[3 : 3 + cap + 15].all()
    assert not backend.written[model.max_len :].any()


@needs_cuda
def test_multi_token_steps_commit_variable_counts():
    """A multi-token backend's variable counts reach the reply in order, stops and the token cap
    cut inside a step's tokens, the next prefill starts after the fed tokens, and a run writes no
    cache row SYNC_EVERY or more positions past the kept tokens."""
    model = FakeModel(stop_at=7)
    model.backend = backend = SpecCountingBackend(7, [1, 3, 2])
    chat = Chat(model)
    sampling = Sampling(0.0, 3, 0.8)
    turn = chat.reply("hi", None, sampling, lambda *_: None)  # stops in a run's first step
    assert turn.tokens == list(range(3, 8))
    assert len(chat.cached) == 8
    assert not backend.written[len(chat.cached) + SYNC_EVERY :].any()

    backend.stop_at.fill_(100)
    backend.calls.zero_()
    turn = chat.reply("again", 4, sampling, lambda *_: None)  # the first run commits 1 + 3 tokens
    assert model.prefills[-1] == (8, 3)
    assert turn.tokens == [11, 12, 13, 14]
    chat.reply("more", 2, sampling, lambda *_: None)
    assert model.prefills[-1] == (15, 3), "the reply's 4 tokens were all fed"

    chat.reply("hot", 3, Sampling(0.5, 3, 0.8), lambda *_: None)
    assert backend.sampling == Sampling(0.5, 3, 0.8)


class VariantBackend(SpecCountingBackend):
    """Logs each step's first fed position and whether it launched the long variant, one
    step per run."""

    max_replay_steps = 1
    long = False

    def __init__(self, stop_at: int, counts: list[int]):
        super().__init__(stop_at, counts)
        self.log = torch.zeros(2, 64, device="cuda", dtype=torch.long)  # (start, long) per call

    def decode(self, token, pos, out, sampling):
        entry = torch.cat((pos.long() + 1, torch.full((1,), int(self.long), device="cuda")))
        self.log.index_copy_(1, self.calls.reshape(1), entry[:, None])
        super().decode(token, pos, out, sampling)


class LongPrefixFake(FakeModel):
    long_prefix = 20

    def __init__(self, capturable: bool):
        super().__init__(stop_at=1000)
        self.backend = VariantBackend(1000, [1, 3, 2])
        self.backend.capturable = capturable

    def use_long(self, long: bool) -> None:
        self.backend.long = long


@needs_cuda
@pytest.mark.parametrize("capturable", [True, False], ids=["replay", "eager"])
def test_runs_launch_the_long_variant_from_its_prefix(capturable):
    """Each run launches the long variant exactly when it starts at ``long_prefix`` or later:
    within a reply that crosses it, and from the first run of a turn that starts past it. The
    replies decode the same tokens as without variants."""
    model = LongPrefixFake(capturable)
    chat = Chat(model)
    chat.decoder(Sampling())  # warm-up and capture launch both variants
    assert not model.backend.long  # later eager calls launch the default variant
    model.backend.calls.zero_()
    # Prompts of 3, 12 and 27 tokens: each reply counts on from its prompt's length.
    for prompt, n, first in (("below", 6, 3), ("across", 12, 12), ("above", 3, 27)):
        reply = chat.reply(prompt, n, Sampling(), lambda *_: None)
        assert reply.tokens == list(range(first, first + n))
    starts, longs = model.backend.log[:, : model.backend.calls.item()].tolist()
    assert longs == [start >= model.long_prefix for start in starts]
    assert min(starts) < model.long_prefix < max(starts)


@pytest.mark.parametrize("capturable", [True, False], ids=["replay", "eager"])
def test_callback_can_switch_streams_between_token_readbacks(monkeypatch, capturable):
    # Model independent CUDA queues on the CPU. Waiting for one stream must not complete a
    # producer or D2H copy queued on the other, regardless of the machine's scheduling.
    class Stream(list):
        def synchronize(self):
            while self:
                self.pop(0)()

    saved, other = Stream(), Stream()
    current = saved

    @contextmanager
    def use(stream):
        nonlocal current
        previous, current = current, stream
        try:
            yield
        finally:
            current = previous

    rows = torch.zeros((1, 2), dtype=torch.long)
    rows[0, 0] = 1
    host = rows.clone()

    class Readback:
        def copy_(self, src, *, non_blocking):
            assert non_blocking
            current.append(lambda: host.copy_(src))

        def tolist(self):
            return host.tolist()

    def run(start):
        current.append(lambda: rows[0, 1].add_(1))

    lengths = []

    def on_token(out, _elapsed):
        nonlocal current
        current = other
        lengths.append(len(out))

    cuda = SimpleNamespace(current_stream=lambda device=None: current, stream=use)
    runtime = SimpleNamespace(cuda=cuda, empty_like=lambda *args, **kwargs: Readback())
    monkeypatch.setattr(chat_module, "torch", runtime)
    chat = Chat.__new__(Chat)
    chat.model = SimpleNamespace(
        backend=SimpleNamespace(capturable=capturable), max_len=32, stops=set()
    )
    chat.pos, chat.cached = torch.zeros(1), [0]
    chat.decoder = lambda _: (run, torch.zeros(1, dtype=torch.long), rows)
    chat.prefill = lambda _, *, reserve: (torch.tensor([1.0]), 1)
    reply = chat.generate([0], 4, Sampling(), on_token)
    assert reply.tokens == [0, 1, 2, 3] and not reply.stopped  # the cap cut it
    assert lengths == sorted(lengths) and lengths[0] < 4, "the reply streams before its end"
    assert current is other

    cancels = []

    def cancel(*args):
        on_token(*args)
        cancels.append(args)
        return False

    current = saved
    chat.generate([0], 4, Sampling(), cancel)
    assert len(cancels) == 1, "a cancelled reply streams no more"
    assert current is other
    assert not saved, "the next turn may reuse the buffers on the callback's stream"

    current = saved
    reply = chat.generate([0], 4, Sampling(), on_token, on_prefill=lambda: False)
    assert reply.tokens == [], "a reply cancelled during its prefill decodes nothing"

    def abort(*args):
        on_token(*args)
        raise RuntimeError("interrupted")

    current = saved
    with pytest.raises(RuntimeError, match="interrupted"):
        chat.generate([0], 4, Sampling(), abort)
    assert not saved, "an exception must also wait for the in-flight replay"


@pytest.mark.parametrize("capturable", [True, False], ids=["replay", "eager"])
def test_failed_callback_rebuilds_rolling_cache(monkeypatch, capturable):
    # A short convolution reads its predecessor from a ring; two runs overwrite the prompt's
    # last slot. CPU storage and synchronous readback keep this independent of CUDA scheduling.
    ring = [0] * (2 * SYNC_EVERY)

    def prefill(ids, start):
        for i, token in enumerate(ids, start):
            previous = ring[(i - 1) % len(ring)] if i else 0
            ring[i % len(ring)] = token
        return F.one_hot(torch.tensor((previous + token + 1) % VOCAB), VOCAB).float()

    stream = SimpleNamespace(synchronize=lambda: None)
    cuda = SimpleNamespace(current_stream=lambda device=None: stream, stream=nullcontext)
    monkeypatch.setattr(
        chat_module, "torch", SimpleNamespace(cuda=cuda, empty_like=lambda t, **_: t.clone())
    )
    backend = SimpleNamespace(
        capturable=capturable, step=lambda token, pos: prefill([token.item()], pos.item())
    )
    chat = Chat.__new__(Chat)
    chat.model = SimpleNamespace(backend=backend, prefill=prefill, max_len=128, stops=set())
    chat.pos, chat.cached = torch.zeros(1, dtype=torch.int32), []
    fed = torch.zeros(1, dtype=torch.long)
    rows = torch.ones(SYNC_EVERY, 2, dtype=torch.long)
    chat.decoder = lambda t: (lambda start: chat.steps(fed, rows, t), fed, rows)

    def interrupt(tokens, elapsed):
        if len(tokens) > 1 + SYNC_EVERY:
            raise RuntimeError("callback interrupted")

    prompt = [7, 8, 9, 10]
    with pytest.raises(RuntimeError, match="callback interrupted"):
        chat.generate(prompt, 32, Sampling(), interrupt)
    extended = [*prompt, 11]
    resumed, _ = chat.prefill(extended)
    assert torch.equal(resumed, prefill(extended, 0)), "extension must match a fresh prefill"


def test_disconnected_prefill_can_checkpoint_and_keep_the_prompt(monkeypatch):
    # Inkling saves its prompt on the launch stream before a disconnected client cancels.
    chat = Chat.__new__(Chat)
    chat.cached = []
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    chat.model = SimpleNamespace(
        backend=None, max_len=32, prefill=lambda ids, start: torch.tensor([1.0])
    )
    chat.decoder = lambda _: (
        lambda: pytest.fail("decoded after disconnect"),
        None,
        torch.zeros(1),
    )
    saved = []

    def save_and_cancel():
        saved.extend(chat.cached)
        return False

    prompt = [1, 2, 3]
    reply = chat.generate(
        prompt, 4, Sampling(), lambda *_: pytest.fail("streamed"), on_prefill=save_and_cancel
    )
    assert reply.prompt_tokens == 3 and reply.tokens == [] and not reply.stopped
    assert saved == chat.cached == prompt
    assert chat.prefill([*prompt, 4])[1] == 1


def epoch_buffers(device):
    from mega_decode.megakernel.launch import Launch, LaunchEpochs

    # Keep references to the buffers a graph captures: replacing them instead of clearing
    # them would leave stale tags live. This model advances the shared state three times a step.
    launch = Launch.__new__(Launch)
    launch.state = torch.zeros(2, dtype=torch.int32, device=device)
    launch.scratch = torch.zeros(8, dtype=torch.int64, device=device)
    return launch.state, launch.scratch, LaunchEpochs([launch], per_step=3)


@needs_cuda
@pytest.mark.parametrize("phase", ["capture", "replay"])
def test_chat_retires_launch_epochs_before_generation_reuse(phase):
    model = FakeModel(stop_at=100)
    chat = Chat(model)
    state, scratch, budget = epoch_buffers("cuda")
    model.backend.reserve_steps = budget.reserve_steps
    step = model.backend.step

    def advance(token, pos):
        state[0].add_(3)
        return step(token, pos)

    model.backend.step = advance
    if phase == "replay":
        run, _, _ = chat.decoder(Sampling())
    # Fast-forward right to the last usable generation without billions of launches.
    budget.reserve_steps((2**32 - 1) // 3 - (2 * SYNC_EVERY if phase == "replay" else 0))
    state[0] = -1
    scratch.fill_(-1)
    if phase == "capture":
        chat.decoder(Sampling())
    else:
        run(0)
    assert not scratch.any()
    assert state[0].item() == 3 * SYNC_EVERY
