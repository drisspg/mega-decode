"""Chat with a checkpoint decoded on the GPU by a megakernel (or a baseline backend), showing
output tokens per second.

The checkpoint's ``config.json`` selects the model family (``FAMILIES``). A family builds a
``ChatModel``: its chat template, a prefill (one forward pass of the new prompt tokens into its
caches) and a ``DecodeBackend`` that decodes one token per step, or a ``MultiTokenBackend`` that
commits a variable number of tokens per step (speculative decoding).

Before the first prompt, the chat compiles the backend's decode kernels that are not in the compile
cache (``kernels()``; after a code change, all of them), several in parallel worker processes.
It warms representative prompt shapes during compilation for an ``IndependentPrefillModel``
that opts in, otherwise afterwards. Both finish before decode capture. Each turn still pays
for processing its actual prompt; uncommon shapes can incur additional setup.

Each turn prefills the new prompt tokens, then decodes. A backend whose step is CUDA-graph
capturable decodes inside one graph of steps feeding up to SYNC_EVERY positions or one wider block,
sampling on the device; the host reads the tokens (and each step's count) once per replay and
streams their text while the next replay decodes. Other backends run the same steps eagerly.
A model with a long-prefix kernel variant (``LongPrefixModel``) gets one graph per variant,
both captured before the first prefill; each run replays the one for the position it starts at.
The conversation's caches carry over between turns; when the chat template re-renders an
earlier turn differently, the caches are rebuilt from the start.
"""

import importlib
import json
import logging
import os
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
import typer
from attn_gym.warpdrive.cache import CacheStorageError, get_cache_path, precompile_calls
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.text import Text

from .device import capture_graph
from .sampling import GREEDY, Sampling, sample_logits
from .spec import DraftModel, SpecStep, TargetBlock

SYNC_EVERY = 8  # Target readback interval; a wider verify block runs once per replay.

# config.json model_type -> the developer CLI's checkpoint and ChatModel loaders.
FAMILIES = {"qwen4_moe": "mega_decode.qwen4.chat"}
SUPPORTED_MODELS = "Qwen/Qwen4-35B-A3B as a Hub repo or a local checkpoint directory"

console = Console()


class DecodeBackend(Protocol):
    """One decode step: feeds ``token`` (one-element device tensor) at position ``pos`` (one-element
    int32 device tensor), writes the model's caches there, and returns fp32 logits ``(vocab,)``.
    ``capturable``: the step reads both on the device and syncs nothing, so it can run inside a
    CUDA graph."""

    capturable: bool

    def kernels(self) -> list[tuple]:
        """The ``jit_cache`` compile calls ``(compile_fn, *args)`` its decode steps launch
        (``attn_gym.warpdrive.cache.precompile_calls``' items); empty without CuTeDSL kernels."""

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class MultiTokenBackend(Protocol):
    """A step that commits ``1 .. tokens_per_step`` tokens (speculative decoding):
    ``decode`` feeds ``token`` at position ``pos + 1`` (``pos``: the last fed position, as
    ``DecodeBackend``'s callers keep it), then writes how many tokens it committed, ``count``,
    into ``out[0]`` and them into ``out[1 : 1 + count]`` (``out``: ``(1 + tokens_per_step,)``
    int64), the last one into ``token`` (not fed yet), and advances ``pos`` by ``count``. It
    may write the caches at up to ``tokens_per_step`` positions from ``pos + 1``.
    A block wider than SYNC_EVERY runs alone. A backend
    may set ``max_replay_steps`` to bound the number of complete steps per host readback."""

    capturable: bool
    tokens_per_step: int

    def kernels(self) -> list[tuple]:
        """As ``DecodeBackend.kernels``."""

    def decode(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling,
    ) -> None: ...


class SpecBackend:
    """Capturable multi-token backend. Query compile calls lazily: prefill policy and
    the grid selected by the target can change after construction."""

    capturable = True

    def __init__(
        self,
        target: TargetBlock,
        drafter: DraftModel,
        *,
        max_replay_steps: int = SYNC_EVERY,
        compile_accept: bool = False,
        step_type: type[SpecStep] | None = None,
        kernel_sources: tuple[Callable[[], list[tuple]], ...] = (),
        **backend_kwargs,
    ):
        super().__init__(**backend_kwargs)
        self.target, self.drafter = target, drafter
        self.tokens_per_step = target.tokens
        self.max_replay_steps = max_replay_steps
        self.decode = (step_type or SpecStep)(target, drafter, compile_accept=compile_accept)
        self._kernel_sources = kernel_sources

    def prefill_kernels(self) -> list[tuple]:
        return []

    def kernels(self) -> list[tuple]:
        # A target and drafter can share a vocabulary head.
        calls = [call for source in self._kernel_sources for call in source()]
        return list(dict.fromkeys(calls + self.prefill_kernels()))


@runtime_checkable
class EpochLimitedBackend(Protocol):
    def reserve_steps(self, steps: int) -> None:
        """Reserve launch generations for at most this many model steps on the current stream."""
        ...


@runtime_checkable
class LongPrefixModel(Protocol):
    """A model whose decode kernels have a variant that is faster for runs starting at
    ``long_prefix`` or more fed positions (None: no such variant at this cache size).
    ``use_long(long)`` selects the variant that later steps launch and graphs capture. Both are
    correct at any position."""

    long_prefix: int | None

    def use_long(self, long: bool) -> None: ...


@runtime_checkable
class IndependentPrefillModel(Protocol):
    """A model that can warm prefill on a worker thread during decode compilation.

    Opt in only when warm_prefill uses no decode compiler, even on a cache miss.
    """

    @property
    def independent_prefill(self) -> bool: ...


class ChatModel(Protocol):
    """A model family's side of the chat."""

    backend: DecodeBackend | MultiTokenBackend
    label: str  # the backend as shown to the user
    device: torch.device  # where the weights and caches live
    max_len: int  # cache capacity in tokens
    stops: set[int]  # token ids that end a reply (not fed)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """The conversation rendered by the chat template, ready for the model's reply."""

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed ``ids`` at positions ``start ..`` into the caches; the last token's logits."""

    def warm_prefill(self) -> torch.Tensor | None:
        """Warm the prompt kernels, returning final logits if available to warm sampling."""

    def reply_decoder(self) -> Callable[[list[int], bool], str]:
        """A fresh terminal decoder. Given new IDs and a final flag, return text to append."""

    def assistant_message(self, ids: list[int]) -> dict:
        """The reply as a chat-template message, for the next turn's history."""


@dataclass(frozen=True)
class ChatOptions:
    """Decode settings. A shortlist contains validated IDs, not a file read during loading."""

    backend: str
    max_len: int = 4096
    sampling: Sampling = GREEDY
    thinking: bool = False
    verify_tokens: int | None = None  # speculative verify block (anchor + drafts)
    draft_token_ids: tuple[int, ...] | None = None
    reasoning_effort: str | None = None
    loops: int | None = None
    adapter: str | None = None
    parallel_prefill: bool | None = None
    show_thinking: bool = False  # Inkling terminal display only; does not change generation
    # auto, bf16 or nvfp4 (Glimmer's full-attention layers, in a checkpoint trained for it)
    kv_cache: str = "bf16"


def quiet_libraries():
    """Hide library chatter the chat cannot act on: the Hub's server-sent advice (an
    unauthenticated-requests notice on every run) and transformers' config warnings (loading the
    tokenizer of a composite checkpoint such as Inkling 2's warns that its ``model_type`` is not
    the tokenizer config's). Errors still print; ``HF_HUB_VERBOSITY`` and
    ``TRANSFORMERS_VERBOSITY`` set by the user win.

    Also pin Triton's FP fusion to its current default (on), which keeps the Triton kernels'
    numerics when Triton 3.10 flips the default and silences its reminder, and hide warpdrive's
    unverified-TMA reports for Attention Gym's linear-attention kernels (``gdn_*``/``kda_*``,
    used by Qwen4 prefill): they are tested upstream and not actionable here. Reports for this
    package's own kernels still print."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    warnings.filterwarnings(
        "ignore",
        message=r"warpdrive: TMA check could not verify .* at (gdn|kda)_\w+\.py:",
        category=UserWarning,
    )
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    for name, var in (
        ("huggingface_hub", "HF_HUB_VERBOSITY"),
        ("transformers", "TRANSFORMERS_VERBOSITY"),
    ):
        if name in sys.modules:  # already configured its logger from the environment
            logging.getLogger(name).setLevel(os.environ[var].upper())


def download(model: str, checkpoint_dir) -> Path:
    """Resolve a checkpoint or adapter directory, drawing one progress bar of bytes written
    to disk only when the Hub has uncached files to download. huggingface_hub's own
    tqdm bars (files fetched, network bytes and bytes written) would be three interleaved lines,
    and one line per redraw under a rich status. ``HF_HUB_DISABLE_PROGRESS_BARS`` and
    non-terminal output hide the bar. A local checkpoint path skips both."""
    if Path(model).exists():
        return checkpoint_dir(model)
    from huggingface_hub.utils import are_progress_bars_disabled
    from tqdm.std import tqdm  # huggingface_hub's dependency, needed only to download

    progress = Progress(
        TextColumn(f"downloading [bold]{model}[/]"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
        disable=not console.is_terminal or are_progress_bars_disabled(),
    )

    class DiskBytes(tqdm):
        """Draws the snapshot's bytes-written bar on ``progress`` and hides the others: the
        file-count bar (unit "it") and the network-bytes bar, whose total is a guess."""

        def __init__(self, *args, **kwargs):
            kwargs.update(gui=True, disable=False)  # gui: count but print nothing
            super().__init__(*args, **kwargs)
            shown = self.unit == "B" and self.desc != "Downloading bytes"
            self.task = progress.add_task("", total=self.total or None) if shown else None

        def display(self, *_, **__):  # tqdm's refresh draws through here
            if self.task is not None and (self.total or self.n):
                progress.update(self.task, completed=self.n, total=self.total or None)
                progress.start()

        def clear(self, *_, **__):  # tqdm's clear writes to the terminal
            pass

    try:
        return checkpoint_dir(model, tqdm_class=DiskBytes)
    finally:
        progress.stop()


def unsupported(reason: str) -> typer.BadParameter:
    return typer.BadParameter(f"{reason}. Supported: {SUPPORTED_MODELS}.", param_hint="--model")


def checkpoint_json(model: str, filename: str, *, revision: str | None) -> dict | None:
    """Read a checkpoint JSON object; return None only for a confirmed missing file."""
    path = Path(model)
    if path.is_file():
        path = path.parent
    if path.is_dir():
        config = path / filename
        try:
            config.lstat()  # A dangling snapshot symlink is unreadable, not absent.
        except FileNotFoundError:
            return None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            HFValidationError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
        )

        try:
            config = Path(hf_hub_download(model, filename, revision=revision))
        except RemoteEntryNotFoundError:  # An offline cache miss does not establish absence.
            return None
        except (EntryNotFoundError, HfHubHTTPError, HFValidationError) as error:
            reason = str(error)  # Keep the Hub's access or recovery instructions.
            if isinstance(error, (RepositoryNotFoundError, HFValidationError)) and not isinstance(
                error, GatedRepoError
            ):
                reason = f"neither a checkpoint directory nor a Hub repo ({type(error).__name__})"
            raise OSError(reason) from error
    data = json.loads(config.read_text())
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    return data


def model_config(model: str, *, revision: str | None = None) -> dict:
    """Read only config.json, not the checkpoint weights."""
    try:
        config = checkpoint_json(model, "config.json", revision=revision)
    except (OSError, TypeError, ValueError) as error:
        raise unsupported(f"could not read config.json in {model!r}: {error}") from error
    if config is None:
        raise unsupported(f"{model!r} does not contain config.json")
    return config


def family_module(model: str, *, revision: str | None = None):
    """Find the family of a Hub repo or local checkpoint before loading any weights."""
    match model_config(model, revision=revision):
        case {"model_type": str(model_type)} if model_type in FAMILIES:
            return importlib.import_module(FAMILIES[model_type])
        case {"model_type": str(model_type)}:
            known = sorted(FAMILIES)
            raise unsupported(f"unsupported model_type {model_type!r} (known: {known})")
        case _:
            raise unsupported(f"{model!r}'s config.json names no model_type")


class CacheFull(typer.BadParameter):
    """A turn whose prompt and reply would not fit the caches."""


def check_room(max_len: int) -> None:
    if max_len <= SYNC_EVERY:  # a warm-up run writes positions 1 .. SYNC_EVERY
        raise CacheFull(f"max_len = {max_len} cannot hold a decode run from position 0")


@dataclass
class Reply:
    """A decoded reply (``Chat.generate``)."""

    tokens: list[int]  # stop token excluded
    prompt_tokens: int  # tokens prefilled (past the cached prefix)
    prefill_s: float
    decode_s: float
    stopped: bool  # ended at a stop token, not at max_new_tokens or by the caller


def extends(ids: list[int], cached: list[int]) -> bool:
    """A nonempty suffix supplies the logits for the first reply token."""
    return len(ids) > len(cached) and ids[: len(cached)] == cached


type Reserve = Callable[[int, int], None]


class Chat:
    """A conversation whose caches can extend the prefix fed so far."""

    def __init__(self, model: ChatModel):
        check_room(model.max_len)
        self.model = model
        self.messages: list[dict] = []
        self.cached: list[int] = []  # token ids whose cache entries are written
        self.pos = torch.zeros(1, device=model.device, dtype=torch.int32)
        self.graphs: dict[Sampling, tuple] = {}  # policy -> (run, token in, rows out)

    @torch.no_grad()
    def prefill(
        self, ids: list[int], *, reserve: Reserve | None = None
    ) -> tuple[torch.Tensor, int]:
        """Feed the tokens past the cached prefix; return the last logits and count fed.

        A sliding cache reserves each ``[start, end)`` at the model's native chunk
        boundaries. Changing those boundaries can change attention rounding.
        """
        # A failed prefill may already have overwritten rolling cache rows.
        cached, self.cached = self.cached, []
        start = len(cached) if extends(ids, cached) else 0
        if reserve is None or not ids:
            logits = self.model.prefill(ids[start:], start)
        else:
            chunk = self.model.prefill_chunk
            for offset in range(start, len(ids), chunk):
                end = min(offset + chunk, len(ids))
                reserve(offset, end)
                logits = self.model.prefill(ids[offset:end], offset)
        self.cached = list(ids)
        return logits, len(ids) - start

    def steps(self, token: torch.Tensor, out: torch.Tensor, sampling: Sampling):
        """One run's decode steps: each feeds ``token`` at the next position (``self.pos`` + 1,
        on the device) and puts the next token into ``token``, recording the tokens it committed
        in its row of ``out`` (``[count, tokens ...]``; one sampled token in a one-token step,
        whose count column stays 1)."""
        backend = self.model.backend
        multi = isinstance(backend, MultiTokenBackend)
        for row in out:
            if multi:
                backend.decode(token, self.pos, row, sampling)
                continue
            self.pos.add_(1)
            logits = backend.step(token, self.pos)
            token.copy_(sample(logits, sampling))
            row[1].copy_(token[0])

    @torch.no_grad()
    def decoder(self, sampling: Sampling):
        """``(run, token in, rows out)``: ``run(start)`` feeds up to SYNC_EVERY positions or one
        block (and at most the backend's ``max_replay_steps`` steps) from position ``start`` (the
        host's count of fed tokens, which picks the kernel variant; ``self.pos`` on the device
        still decides where the steps write), replaying a CUDA graph when the backend is
        capturable. Each output row is ``[count, tokens ...]``."""
        sampling = check_sampling(sampling)
        if sampling in self.graphs:
            return self.graphs[sampling]
        backend = self.model.backend
        per_step = self.tokens_per_step()
        steps = min(
            max(1, SYNC_EVERY // per_step), getattr(backend, "max_replay_steps", SYNC_EVERY)
        )
        token = torch.zeros(1, device=self.pos.device, dtype=torch.long)
        out = torch.ones(steps, 1 + per_step, device=self.pos.device, dtype=torch.long)
        reserve = backend.reserve_steps if isinstance(backend, EpochLimitedBackend) else None
        model = self.model
        long_prefix = model.long_prefix if isinstance(model, LongPrefixModel) else None

        def variant(long: bool) -> Callable[[], None]:
            def run():
                if long_prefix is not None:
                    model.use_long(long)
                self.steps(token, out, sampling)

            if backend.capturable:
                if reserve is not None:
                    reserve(2 * steps)  # warm-up and capture, before switching streams
                # Warm-up writes real cache rows. Rebuild the next prefix from position 0.
                self.cached = []

                def warm_up():
                    self.pos.fill_(0)
                    run()

                graph, _ = capture_graph(self.pos.device, warm_up, run)
                run = graph.replay
            return run

        longs = (False, True) if long_prefix is not None else (False,)
        try:
            runs = {long: variant(long) for long in longs}
        finally:
            if long_prefix is not None:
                model.use_long(False)  # Eager calls outside the graphs keep the default.

        def run(start: int):
            if reserve is not None:
                reserve(steps)
            runs[long_prefix is not None and start >= long_prefix]()

        self.graphs[sampling] = (run, token, out)
        return self.graphs[sampling]

    def tokens_per_step(self) -> int:
        """One full step must fit after the warm-up anchor."""
        backend = self.model.backend
        per_step = backend.tokens_per_step if isinstance(backend, MultiTokenBackend) else 1
        if not 1 <= per_step < self.model.max_len:
            raise ValueError(f"invalid block width {per_step} for max_len = {self.model.max_len}")
        return per_step

    def reply(
        self, prompt: str, max_new_tokens: int | None, sampling: Sampling, on_token
    ) -> Reply:
        """Answer ``prompt`` (``generate``). A rejected turn leaves the history unchanged."""
        model = self.model
        self.messages.append({"role": "user", "content": prompt})
        try:
            reply = self.generate(
                model.prompt_ids(self.messages), max_new_tokens, sampling, on_token
            )
        except Exception:
            self.messages.pop()
            raise
        self.messages.append(model.assistant_message(reply.tokens))
        return reply

    def room(self, ids: list[int]) -> int:
        """Leave room for an in-flight replay even if the reply stops at its first token."""
        return self.model.max_len - len(ids) - max(SYNC_EVERY, self.tokens_per_step()) - 1

    def generate(
        self,
        ids: list[int],
        max_new_tokens: int | None,
        sampling: Sampling,
        on_token: Callable[[list[int], float], bool | None],
        *,
        on_prefill: Callable[[], bool | None] | None = None,
        reserve: Reserve | None = None,
    ) -> Reply:
        """Decode a reply to the rendered prompt ``ids``, streaming through
        ``on_token(ids, elapsed)``. ``on_prefill`` can checkpoint the prompt on the current
        stream before decode overwrites it. Either callback may return False to end the reply.
        ``reserve(start, end)`` prepares KV before each prefill chunk and decode replay.
        ``max_new_tokens``: None decodes until a stop token or full caches."""
        model = self.model
        sampling = check_sampling(sampling)
        room = self.room(ids)
        max_new_tokens = room if max_new_tokens is None else max_new_tokens
        if not 0 < max_new_tokens <= room:
            raise CacheFull(f"the conversation would pass max_len = {model.max_len}")
        # A lazy capture, unlike explicit startup preparation, happens inside a seeded turn.
        capturing = (
            sampling.temperature > 0 and model.backend.capturable and sampling not in self.graphs
        )
        with _fork_rng(self.pos.device) if capturing else nullcontext():
            run, fed, rows = self.decoder(sampling)  # before prefill: warm-up writes caches
        start = time.perf_counter()
        logits, prefilled = self.prefill(ids, reserve=reserve)
        token = sample(logits, sampling)
        stream = torch.cuda.current_stream(rows.device)
        stream.synchronize()
        prefill_s = time.perf_counter() - start
        if on_prefill is not None and on_prefill() is False:
            return Reply([], prefilled, prefill_s, 0.0, False)
        # One run decodes a batch on the GPU; the host then reads them, looks for
        # a stop token and streams text. A replayed graph decodes the next run meanwhile; an
        # eager run blocks the host, so the text streams first. Steps past a stop are discarded
        # (their cache rows are overwritten by the next prefill).
        stream_first = not model.backend.capturable
        host_rows = torch.empty_like(rows, device="cpu", pin_memory=True)

        def enqueue_readback():
            # A callback may switch streams. Order the D2H copy with its producer on the
            # stream we synchronize before reading the pinned storage.
            with torch.cuda.stream(stream):
                position = len(cached) + fed_count  # only commits from completed runs
                if reserve is not None:
                    reserve(position, position + rows.shape[0] * (rows.shape[1] - 1))
                run(position)
                host_rows.copy_(rows, non_blocking=True)

        # A failed callback must not leave a reusable prefix after decode wraps a cache ring.
        cached, self.cached = self.cached, []
        out: list[int] = []
        with torch.cuda.stream(stream):
            fed.copy_(token)
            self.pos.fill_(len(cached) - 1)  # each step feeds at pos + 1
            tokens = [int(fed.item())]  # the prefill's token leads
        fed_count, done, stopped = 0, False, False  # tokens the runs fed
        start = time.perf_counter()
        enqueue_readback()
        while not done:
            stream.synchronize()
            for count, *committed in host_rows.tolist():
                tokens += committed[:count]
                fed_count += count  # a step feeds as many tokens as it commits
            for t in tokens:
                stopped = t in model.stops
                if stopped or len(out) == max_new_tokens:
                    done = True
                    break
                out.append(t)
            tokens = []
            if stream_first and on_token(out, time.perf_counter() - start) is False:
                break
            if not done:  # its buffers were read: the next run may overwrite them
                enqueue_readback()
            if not stream_first:
                resume = False
                try:
                    resume = on_token(out, time.perf_counter() - start) is not False
                finally:
                    if not resume and not done:
                        # Drain the in-flight replay before a caller restores or reuses caches.
                        stream.synchronize()
                if not resume:
                    break
        decode_s = time.perf_counter() - start
        cached.extend(out[:fed_count])  # the last run's final token was not fed
        self.cached = cached
        return Reply(out, prefilled, prefill_s, decode_s, stopped)

    def restart(self):
        self.messages, self.cached = [], []


def check_temperature(temperature: float) -> None:
    """A sampling temperature is finite; 0 (or less) decodes greedily."""
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not -sys.float_info.max <= temperature <= sys.float_info.max
    ):
        raise typer.BadParameter(f"--temperature must be finite, got {temperature!r}")


def check_sampling(sampling: Sampling) -> Sampling:
    """Validate the public policy and give Dynamo native scalar constants, not NumPy tensors."""
    temperature, top_k, top_p = sampling
    check_temperature(temperature)
    if type(top_k) is not int or top_k < 0:
        raise typer.BadParameter(f"--top-k must be a nonnegative integer, got {top_k!r}")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise typer.BadParameter(f"--top-p must be in (0, 1], got {top_p!r}")
    return Sampling(float(temperature), top_k, float(top_p))


def _fork_rng(device: torch.device):
    return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])


@torch.no_grad()
def sample(logits: torch.Tensor, sampling: Sampling) -> torch.Tensor:
    """The next token as a one-element device tensor: no host sync. Always without gradients,
    so a compiled draw that warm-up prepared serves the scheduler's no_grad requests."""
    if sampling.temperature <= 0:
        return logits.argmax().reshape(1)
    token, _ = sample_logits(logits, sampling)
    return token.reshape(1)


def stats_line(tokens: int, seconds: float, prompt_tokens: int, prefill_s: float) -> Text:
    rate = tokens / seconds if seconds > 0 else 0.0
    line = Text()
    line.append(f"{rate:,.0f} tok/s", style="bold green")
    line.append(f"  {tokens} tokens in {seconds:.2f} s", style="dim")
    if tokens:
        line.append(f"  {1e3 * seconds / tokens:.2f} ms/token", style="dim")
    line.append(f"  prefill {prompt_tokens} tokens in {1e3 * prefill_s:.0f} ms", style="dim")
    return line


def compile_kernels(calls: list[tuple]):
    """Compile those of ``calls`` (``DecodeBackend.kernels``) missing from the disk cache,
    drawing their progress; says nothing when all are cached. Several compile in parallel worker
    processes (``precompile_calls``). A single one, and those the disk cache cannot hold
    (``CUTE_DSL_NO_CACHE``, a cache directory it cannot lock or write), compile here one at a
    time, as their first launch would."""
    disk = all(fn.disk_cache_enabled() for fn, *_ in calls)
    cold = [(fn, *args) for fn, *args in calls if not (disk and fn.is_cached(*args))]
    if not cold:
        return
    cache = str(get_cache_path()).replace(str(Path.home()), "~", 1)
    note = f"first run after a code change; cached in {cache} afterwards"
    console.print(f"[dim]compiling {len(cold)} kernels ({note if disk else 'disk cache off'})[/]")
    # A narrow line: rich drops the bar and counts when the columns overflow the terminal.
    progress = Progress(
        SpinnerColumn(),
        TextColumn("compiling kernels"),
        BarColumn(bar_width=24),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )
    start = time.perf_counter()
    with progress:
        task = progress.add_task("", total=len(cold))

        def compile_here(calls: list[tuple]):
            for fn, *args in calls:
                fn(*args)  # the launch's own lookup, which compiles without a usable disk cache
                progress.advance(task)

        if not disk or len(cold) == 1:  # one kernel: skip the compiler process's startup
            compile_here(cold)
        else:
            try:
                precompile_calls(
                    cold,
                    workers=min(len(cold), os.cpu_count() or 1),
                    progress=lambda done, _: progress.update(task, completed=done),
                )
            except CacheStorageError as error:
                console.print(Text(f"{error}\ncompiling the rest in this process", "yellow"))
                compile_here([(fn, *args) for fn, *args in cold if not fn.is_cached(*args)])
    kernels = f"{len(cold)} kernel" + "s" * (len(cold) > 1)
    where = f" ({cache})" if disk else ""
    console.print(f"[dim]compiled {kernels} in {time.perf_counter() - start:.0f} s{where}[/]")


def prepare(chat: Chat, sampling: Sampling):
    """Prepare the family's prompt kernels and its decode graph before accepting requests."""
    sampling = check_sampling(sampling)
    calls = chat.model.backend.kernels()
    overlap = isinstance(chat.model, IndependentPrefillModel) and chat.model.independent_prefill
    if not overlap:
        compile_kernels(calls)
    start = time.perf_counter()
    chat.cached = []  # warm-up overwrites real cache rows
    with ExitStack() as startup:
        prefill = chat.model.warm_prefill
        if overlap:
            # Keep precompile_calls on the main thread for signal handling.
            # The first Ctrl-C waits for the worker before releasing its KV pages.
            # A second can interrupt the join while the worker still writes to them.
            stream = torch.cuda.current_stream(chat.pos.device)

            def warm():
                with torch.cuda.device(chat.pos.device), torch.cuda.stream(stream):
                    return chat.model.warm_prefill()

            worker = startup.enter_context(ThreadPoolExecutor(max_workers=1))
            # Inherit the caller's KV allocation context as well as its CUDA stream.
            prefill = worker.submit(copy_context().run, warm).result
            compile_kernels(calls)
        status = startup.enter_context(console.status("warming up prefill"))
        logits = prefill()
        status.update("warming up decode")
        if logits is not None:
            # Warm the full-vocab seed (including greedy argmax) even with a shortlist.
            # An extra draw at positive temperature must not advance the RNG.
            with _fork_rng(logits.device):
                sample(logits, sampling)
        chat.decoder(sampling)
        torch.cuda.synchronize(chat.pos.device)
    elapsed = time.perf_counter() - start
    note = " (including kernel preparation)" if overlap else ""
    console.print(f"[dim]warmed up prefill and decode in {elapsed:.1f} s{note}[/]")


def run_turn(chat: Chat, prompt: str, max_new_tokens: int | None, sampling: Sampling):
    """Stream the reply as plain text (appended, so replies taller than the terminal keep
    scrolling), then its stats."""
    decode = chat.model.reply_decoder()
    consumed = 0

    def write(tokens: list[int], final: bool = False):
        nonlocal consumed
        text = decode(tokens[consumed:], final)
        consumed = len(tokens)
        if text:
            console.out(text, end="", highlight=False)
            console.file.flush()

    reply = chat.reply(prompt, max_new_tokens, sampling, lambda out, elapsed: write(out))
    write(reply.tokens, final=True)
    console.print()
    console.print(
        stats_line(len(reply.tokens), reply.decode_s, reply.prompt_tokens, reply.prefill_s)
    )


def run_chat(chat: Chat, model: str, max_new_tokens: int | None, sampling: Sampling) -> None:
    """Stream terminal turns against one resident conversation."""
    max_len = chat.model.max_len
    console.print(
        f"[bold]{model}[/] on {chat.model.label}, {max_len} tokens. Empty line or Ctrl-D to quit."
    )
    while True:
        try:
            text = console.input("[bold cyan]you>[/] ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            break
        try:
            run_turn(chat, text, max_new_tokens, sampling)
        except CacheFull:
            console.print(
                f"[yellow]The conversation filled max_len = {max_len}: starting over.[/]"
            )
            chat.restart()
            try:
                run_turn(chat, text, max_new_tokens, sampling)
            except CacheFull as error:
                console.print(f"[red]{error}[/]")


def load_chat(
    family, model: str, options: ChatOptions, *, device: torch.device, revision: str | None = None
) -> Chat:
    """The chat on ``family``'s model ``model`` (a Hub repo or checkpoint directory) on
    ``device``, its kernels compiled and its decode step captured (``prepare``)."""
    # Before the spinner (it garbles bars); the backend chooses the checkpoint files.
    resolve = partial(family.checkpoint_dir, options=options)
    if revision is not None:
        resolve = partial(resolve, revision=revision)
    checkpoint = download(model, resolve)
    with console.status(f"loading {model} for the {options.backend} backend"):
        chat_model = family.load_chat_model(checkpoint, options, device=device)
        torch.cuda.synchronize(chat_model.device)
    sampling = options.sampling
    policy = (
        f"T={sampling.temperature:g}, top-k={sampling.top_k}, top-p={sampling.top_p:g}"
        if sampling.temperature > 0
        else "greedy"
    )
    console.print(f"Sampling: {policy}")
    chat = Chat(chat_model)
    prepare(chat, sampling)
    return chat
