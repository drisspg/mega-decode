"""Select a checkpoint, decode backend and matching chat/server driver for a conversation."""

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import ClassVar, Literal

import torch
import typer

from .glimmer import chat as glimmer_chat
from .glimmer import serve as glimmer_serve
from .inkling import chat as inkling_chat
from .inkling import ref as inkling_ref
from .inkling import serve as inkling_serve
from .megakernel import chat as driver
from .megakernel import serve
from .megakernel.batch import UnsupportedBatch
from .megakernel.device import available_hardware, current_device
from .megakernel.dynamic import DynamicPool
from .megakernel.paging import current_pool
from .megakernel.scheduler import AUTO_WIDTH, Scheduler
from .qwen4 import chat as qwen4_chat
from .qwen4 import ref as qwen4_ref
from .qwen4.serve import MODEL as QWEN4_MODEL
from .qwen4.serve import Qwen4Server

Model = Literal["inkling", "qwen4", "glimmer"]
Backend = Literal["megakernel", "megakernel-spec", "spark"]
Precision = Literal["fp8", "bf16", "nvfp4"]
KVCache = Literal["auto", "bf16", "nvfp4"]


@dataclass(frozen=True)
class Profile(ABC):
    """One resident chat, exposed through the same terminal and HTTP drivers."""

    checkpoint: str
    settings: driver.ChatOptions
    device: torch.device  # the GPU the settings were chosen for, which loading uses
    batch_size: int | None = None
    provider: ClassVar[Model]
    server: ClassVar[type[serve.Server]]

    def load(self) -> driver.Chat:
        driver.quiet_libraries()
        return self.load_chat()

    @abstractmethod
    def load_chat(self) -> driver.Chat: ...

    def generate(self, prompt: str, max_tokens: int) -> None:
        driver.run_turn(self.load(), prompt, max_tokens, self.settings.sampling)

    def chat(self, max_tokens: int | None) -> None:
        driver.run_chat(self.load(), self.checkpoint, max_tokens, self.settings.sampling)

    def handler(self, sessions: int | None = 1) -> type[BaseHTTPRequestHandler]:
        return serve.make_handler(self.server(self.load(), self.settings.sampling), sessions)

    def batch_server(self) -> tuple[serve.Server, Scheduler]:
        chat = self.load()
        sampling = self.settings.sampling
        server = self.server(chat, sampling)
        pool = current_pool.get()
        if isinstance(pool, DynamicPool):
            pool.reset(server.session_tensors(64))
        target = chat.model.backend if self.provider == "qwen4" else chat.model
        create = partial(batch_driver(self.provider), target.weights, sampling=sampling)
        if self.provider == "glimmer":
            # Batch caches store what the chat's cache does, which sized slot_bytes below.
            create = partial(create, kv=target.cache.kv_format)
        draft = chat.model.backend.drafter if self.settings.backend == "megakernel-spec" else None
        draft_bytes = 0
        if draft is not None:
            draft_bytes = cache_bytes(
                draft.context.cache if self.provider == "qwen4" else draft.cache
            )
        if self.provider == "inkling" and draft is not None:
            create = partial(create, prompt=chat.model.backend)
        capacity = self.settings.max_len
        slot_bytes = cache_bytes(target.cache)

        def build():
            # Capture before the first request. No weights, scratch or graphs are
            # allocated by the handoff on a live token stream.
            # GB10 shares RAM with the host. Leave a quarter for scratch, prefill and the OS.
            free, _ = torch.cuda.mem_get_info(self.device)
            budget = free * 3 // 4
            packed = self.provider == "glimmer" and getattr(target.weights, "packed", False)
            length = capacity
            width = min(AUTO_WIDTH, budget // slot_bytes)
            drafts = 0
            pair_create = wide_create = create
            if self.provider == "glimmer":
                speculative = min(AUTO_WIDTH, budget // (slot_bytes + draft_bytes))
                if draft and speculative >= 2:
                    drafts = width = speculative
                elif packed:
                    raise UnsupportedBatch(
                        "Not enough free memory for a packed Glimmer batch with its draft"
                    )
                elif width < 2:
                    raise UnsupportedBatch("Not enough free memory for two full contexts")
            elif self.provider == "inkling":
                sampled = sampling.temperature > 0
                # Preserve a useful context before trading rows for extra drafters.
                floor = max(inkling_chat.BLOCK, min(target.cache.max_len // 2, 8192))
                for needed in (floor, inkling_chat.BLOCK):
                    plan = inkling_slots(
                        target.cache,
                        budget,
                        needed,
                        draft.cache if draft else None,
                        sampled=sampled,
                    )
                    if plan is not None:
                        break
                else:
                    return None
                width, length, drafts = plan
                if isinstance(pool, DynamicPool) and length < capacity:
                    # Keep rows page-aligned even when the memory budget shortens a slot.
                    rows = pool.size // (target.cache.k.size(-1) * target.cache.k.element_size())
                    if length >= rows:
                        length -= length % rows
                if drafts:
                    # At most eight verifier rows; admission checks the final write.
                    steps = min(4, self.settings.verify_tokens) if sampled else 2
                    wide_create = partial(create, verify_tokens=2)
                    pair_create = partial(create, verify_tokens=steps)
            elif width < 2:
                raise UnsupportedBatch("Not enough free memory for two full contexts")
            elif self.provider == "qwen4" and draft is not None:
                if width * (slot_bytes + draft_bytes) <= budget:
                    drafts = width
                elif width * slot_bytes + 2 * draft_bytes <= budget:
                    drafts = 2

            # Build from the largest allocation. All narrower graphs share its
            # leading rows, but have private launch epochs and scratch.
            wide = None
            for size in range(width, 1, -1):
                factory = pair_create if size == 2 else wide_create
                use_draft = draft if size <= drafts else None
                # Leave the exception handler before retrying: the traceback owns
                # any tensors allocated by a partially constructed batch.
                attempts = (
                    (use_draft, None)
                    if wide is None and use_draft and not packed
                    else (use_draft,)
                )
                for candidate in attempts:
                    try:
                        build_batch = factory if candidate is use_draft else create
                        wide = build_batch(size, length, draft=candidate, wider=wide)
                    except (torch.OutOfMemoryError, UnsupportedBatch) as error:
                        if (
                            packed
                            and wide is None
                            and size == 2
                            and isinstance(error, torch.OutOfMemoryError)
                        ):
                            raise UnsupportedBatch(
                                "Not enough free memory for a packed Glimmer batch with its draft"
                            ) from error
                        if wide is None and size == 2 and candidate is attempts[-1]:
                            raise
                        continue
                    if candidate is not use_draft:
                        drafts = 2 if size > 2 and self.provider != "glimmer" else 0
                    break
            return wide

        if self.batch_size is None:
            print("Preparing concurrent decode graphs...", file=sys.stderr)
            try:
                batch = build()
            except (UnsupportedBatch, torch.OutOfMemoryError) as error:
                print(f"{error}; continuing serially.", file=sys.stderr)
                batch = None
            return server, Scheduler(
                batch, chat.model.stops, sampling, solo=chat, solo_prefix=server.session_tensors
            )
        if draft is not None:
            create = partial(create, draft=draft)
        free, _ = torch.cuda.mem_get_info(self.device)
        if (
            not isinstance(pool, DynamicPool)
            and self.batch_size * (slot_bytes + draft_bytes) > free
        ):
            raise typer.BadParameter(
                "Not enough free memory for these caches; reduce --batch-size or --max-len"
            )
        try:
            batch = create(self.batch_size, capacity)
        except UnsupportedBatch as error:
            raise typer.BadParameter(str(error), param_hint="--batch-size") from error
        return server, Scheduler(batch, chat.model.stops, sampling)


class Inkling(Profile):
    provider = "inkling"
    server = inkling_serve.Server

    def load_chat(self) -> driver.Chat:
        if not torch.cuda.is_available():
            raise typer.BadParameter("Inkling requires a CUDA GPU")
        return driver.load_chat(inkling_chat, self.checkpoint, self.settings, device=self.device)


class Qwen4(Profile):
    provider = "qwen4"
    server = Qwen4Server

    def load_chat(self) -> driver.Chat:
        revision = qwen4_ref.checkpoint_revision(self.checkpoint)
        return driver.load_chat(
            qwen4_chat, self.checkpoint, self.settings, device=self.device, revision=revision
        )


class Glimmer(Profile):
    provider = "glimmer"
    server = glimmer_serve.GlimmerServer

    def load_chat(self) -> driver.Chat:
        return driver.load_chat(
            glimmer_chat,
            self.checkpoint,
            self.settings,
            device=self.device,
            revision=glimmer_chat.checkpoint_revision(self.checkpoint),
        )


def cache_bytes(cache) -> int:
    """One full history, including recurrent rings and index tensors."""
    nbytes = getattr(cache, "nbytes", None)  # a layered cache counts its own planes
    return sum(t.nbytes for t in vars(cache).values()) if nbytes is None else nbytes


def inkling_slots(
    cache: inkling_ref.InklingCache, budget: int, needed: int, draft=None, *, sampled: bool = False
) -> tuple[int, int, int] | None:
    """Fit (target slots, length, draft slots), favoring more live histories over speculation."""
    kv = cache.k.nbytes + cache.v.nbytes
    rings = cache_bytes(cache) - kv
    block = inkling_chat.BLOCK
    target_bytes = kv // (cache.max_len // block)
    draft_bytes = 0 if draft is None else cache_bytes(draft) // (draft.max_len // block)
    for width in range(AUTO_WIDTH, 1, -1):
        counts = (width, 2, 0) if sampled and width > 2 else (2, 0)
        for drafts in counts if draft is not None else (0,):
            # DSpark rounds up a full extra KV block for its eight rows of lookahead.
            free = budget - width * rings - drafts * draft_bytes
            per_block = width * target_bytes + drafts * draft_bytes
            length = min(cache.max_len, free // per_block * block)
            if length >= needed:
                return width, length, drafts
    return None  # Try another pair of prompts later.


def batch_driver(model: Model):
    if model == "qwen4":
        from .qwen4.batch import DecodeBatch
    elif model == "inkling":
        from .inkling.batch import DecodeBatch
    else:
        from .glimmer.batch import DecodeBatch
    return DecodeBatch


def check_precision(
    checkpoint: Path | None, precision: Precision | None, choices: tuple[str, ...], model: Model
) -> None:
    """``--precision`` picks one of ``model``'s Hub checkpoints; a local one declares its own."""
    if precision is None:
        return
    if checkpoint is not None:
        raise typer.BadParameter("--precision selects a Hub checkpoint; omit it with --checkpoint")
    if precision not in choices:
        raise typer.BadParameter(f"--model {model} accepts --precision {' or '.join(choices)}")


def profile(
    model: Model,
    checkpoint: Path | None = None,
    temperature: float | None = None,
    backend: Backend | None = None,
    draft_vocab: Path | None = None,
    *,
    precision: Precision | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    max_len: int | None = None,
    verify_tokens: int | None = None,
    thinking: bool | None = None,
    loops: int | None = None,
    parallel_prefill: bool | None = None,
    adapter: str | None = None,
    reasoning_effort: str | None = None,
    show_thinking: bool = False,
    batch_size: int | None = None,
    kv_cache: KVCache = "auto",
) -> Profile:
    if batch_size is not None:
        try:
            batch_driver(model).check_width(batch_size)
        except ValueError as error:
            raise typer.BadParameter(str(error), param_hint="--batch-size") from error
        if backend == "megakernel-spec":
            if verify_tokens is None:
                verify_tokens = 2
            if model == "qwen4" and verify_tokens != 2:
                raise typer.BadParameter("Qwen4 batches require --verify-tokens 2")
        elif backend in (None, "megakernel"):
            backend = "megakernel"
        else:
            raise typer.BadParameter(
                "--batch-size requires --backend megakernel or megakernel-spec"
            )
    if checkpoint is not None and not (checkpoint / "config.json").is_file():
        raise typer.BadParameter(f"Missing config.json in {checkpoint}", param_hint="--checkpoint")
    if kv_cache == "nvfp4" and model != "glimmer":
        raise typer.BadParameter("--kv-cache nvfp4 applies only to --model glimmer")
    device = current_device()
    hw = available_hardware(device)
    spark = hw is not None and hw.gb10
    if model != "inkling":
        for name, value in (
            ("--loops", loops),
            ("--parallel-prefill", parallel_prefill),
            ("--adapter", adapter),
            ("--show-thinking", show_thinking or None),
        ):
            if value is not None:
                raise typer.BadParameter(f"{name} applies only to --model inkling")
    if model == "qwen4":
        if reasoning_effort is not None:
            raise typer.BadParameter(
                "--reasoning-effort applies only to --model inkling or glimmer"
            )
        check_precision(checkpoint, precision, ("fp8", "bf16"), "qwen4")
        if backend is None:
            backend = qwen4_chat.DEFAULT_BACKEND
        if max_len is None:
            max_len = 32768 if spark else 524288
        model_id = str(checkpoint or (QWEN4_MODEL if precision == "bf16" else qwen4_ref.FP8_MODEL))
        settings = qwen4_chat.check_options(
            model_id,
            backend=backend,
            max_len=max_len,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            thinking=bool(thinking),
            verify_tokens=verify_tokens,
            draft_vocab=draft_vocab,
            revision=qwen4_ref.checkpoint_revision(model_id),
            device=device,
        )
        return Qwen4(model_id, settings, device, batch_size)

    for name, value in (("--draft-vocab", draft_vocab), ("--thinking", thinking)):
        if value is not None:
            raise typer.BadParameter(f"{name} applies only to --model qwen4")
    if model == "inkling" and precision is not None:
        raise typer.BadParameter("--precision applies only to --model qwen4 or glimmer")
    if backend == "spark":
        raise typer.BadParameter("--backend spark applies only to --model qwen4")
    sampling = driver.check_sampling(
        driver.Sampling(
            1.0 if temperature is None else temperature,
            0 if top_k is None else top_k,
            1.0 if top_p is None else top_p,
        )
    )
    if model == "glimmer":
        selected = backend or "megakernel-spec"
        if selected == "megakernel-spec" and verify_tokens is None:
            verify_tokens = glimmer_chat.BLOCK
        settings = driver.ChatOptions(
            backend=selected,
            max_len=glimmer_chat.DEFAULT_MAX_LEN if max_len is None else max_len,
            sampling=sampling,
            verify_tokens=verify_tokens,
            reasoning_effort="high" if reasoning_effort is None else reasoning_effort,
            kv_cache=kv_cache,
        )
        check_precision(checkpoint, precision, ("bf16", "nvfp4"), "glimmer")
        if checkpoint is not None:
            glimmer_chat.check_checkpoint(checkpoint, settings)
        elif kv_cache == "nvfp4" and precision != "nvfp4":
            raise typer.BadParameter(
                "--kv-cache nvfp4 needs --precision nvfp4 or a --checkpoint trained for it"
            )
        glimmer_chat.check_options(settings, device=device)
        if batch_size is not None and selected == "megakernel-spec" and checkpoint is None:
            from .glimmer.batch import check_spec_width

            try:
                check_spec_width(batch_size, glimmer_chat.BLOCK, hw.sms)
            except ValueError as error:
                raise typer.BadParameter(str(error), param_hint="--batch-size") from error
        model_id = glimmer_chat.NVFP4_MODEL if precision == "nvfp4" else glimmer_serve.MODEL
        return Glimmer(str(checkpoint or model_id), settings, device, batch_size)

    available = "megakernel-spec"
    if checkpoint is not None:
        if not (checkpoint / "hf_quant_config.json").is_file():
            available = "reference"
        elif not (checkpoint / "mtp.safetensors").is_file():
            available = "megakernel"
    if backend is not None and available == "reference":
        raise typer.BadParameter(
            f"--backend {backend} needs packed weights (hf_quant_config.json)"
        )
    if backend == "megakernel-spec" and available != backend:
        raise typer.BadParameter("--backend megakernel-spec needs mtp.safetensors in --checkpoint")
    selected = backend or available
    if selected == "megakernel-spec":
        if verify_tokens is None:
            verify_tokens = inkling_chat.SPEC_TOKENS
        if parallel_prefill is None:
            parallel_prefill = True
    elif parallel_prefill is not None:
        raise typer.BadParameter("selecting a prefill mode requires --backend megakernel-spec")
    if adapter is None and checkpoint is None:
        adapter = inkling_ref.PI_ADAPTER
    if max_len is None:
        max_len = 131072 if checkpoint is None else 40960
    settings = driver.ChatOptions(
        backend=selected,
        max_len=max_len,
        adapter=adapter or None,
        reasoning_effort="high" if reasoning_effort is None else reasoning_effort,
        sampling=sampling,
        verify_tokens=verify_tokens,
        parallel_prefill=bool(parallel_prefill),
        loops=loops,
        show_thinking=show_thinking,
    )
    inkling_chat.check_options(settings)
    if settings.verify_tokens == 8 and spark:
        raise typer.BadParameter("--verify-tokens 8 exceeds DGX Spark shared memory; use 2 or 4")
    return Inkling(str(checkpoint or inkling_ref.MODEL), settings, device, batch_size)
