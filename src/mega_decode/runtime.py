"""Select a checkpoint, decode backend and matching chat/server driver for a conversation."""

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import torch
import typer

from . import batching
from .glimmer import chat as glimmer_chat
from .glimmer import serve as glimmer_serve
from .glimmer import vision as glimmer_vision
from .inkling import chat as inkling_chat
from .inkling import ref as inkling_ref
from .inkling import serve as inkling_serve
from .inkling import vision as inkling_vision
from .megakernel import chat as driver
from .megakernel import serve
from .megakernel.batch import UnsupportedBatch
from .megakernel.device import available_hardware, current_device
from .megakernel.dynamic import DynamicPool
from .megakernel.paging import current_pool
from .megakernel.scheduler import Scheduler
from .options import QWEN4_MODEL, Backend, KVCache, Model, Precision, check_model_options
from .qwen4 import chat as qwen4_chat
from .qwen4 import ref as qwen4_ref
from .qwen4 import vision as qwen4_vision
from .qwen4.serve import Qwen4Server


@dataclass(frozen=True)
class Profile(ABC):
    """One resident chat, exposed through the same terminal and HTTP drivers."""

    checkpoint: str
    settings: driver.ChatOptions
    device: torch.device  # the GPU the settings were chosen for, which loading uses
    batch_size: int | None = None
    provider: ClassVar[Model]
    server: ClassVar[type[serve.Server]]
    vision: ClassVar[ModuleType]

    def load(self) -> driver.Chat:
        driver.quiet_libraries()
        return self.load_chat()

    @property
    def images(self) -> bool:
        """The pinned releases have a tower; local checkpoints can be text-only."""
        path = Path(self.checkpoint)
        return not path.is_dir() or self.vision.unsupported(path) is None

    @abstractmethod
    def load_chat(self) -> driver.Chat: ...

    def generate(self, prompt: str, max_tokens: int) -> None:
        driver.run_turn(self.load(), prompt, max_tokens, self.settings.sampling)

    def chat(self, max_tokens: int | None) -> None:
        driver.run_chat(self.load(), self.checkpoint, max_tokens, self.settings.sampling)

    def batch_server(self) -> tuple[serve.Server, Scheduler]:
        chat = self.load()
        sampling = self.settings.sampling
        server = self.server(chat, sampling)
        pool = current_pool.get()
        if isinstance(pool, DynamicPool):
            pool.reset(server.session_tensors(64))
        batches = batching.Batches(self.provider, chat.model, self.settings)
        if self.batch_size is None:
            print("Preparing concurrent decode graphs...", file=sys.stderr)
            try:
                # GB10 shares RAM with the host. Leave a quarter for scratch, prefill and the OS.
                # The first image still needs its share after that.
                free, _ = torch.cuda.mem_get_info(self.device)
                batch = batches.automatic(max(0, free - server.reserve) * 3 // 4)
            except (UnsupportedBatch, torch.OutOfMemoryError) as error:
                print(f"{error}; continuing serially.", file=sys.stderr)
                batch = None
            return server, Scheduler(
                batch,
                chat.model.stops,
                sampling,
                solo=chat,
                solo_prefix=server.session_tensors,
                reserve=server.reserve,
            )
        try:
            free, _ = torch.cuda.mem_get_info(self.device)
            batch = batches.fixed(self.batch_size, free)
        except UnsupportedBatch as error:
            raise typer.BadParameter(str(error), param_hint="--batch-size") from error
        if batch is None:
            raise typer.BadParameter(
                "Not enough free memory for these caches; reduce --batch-size or --max-len"
            )
        return server, Scheduler(batch, chat.model.stops, sampling, reserve=server.reserve)


class Inkling(Profile):
    provider = "inkling"
    vision = inkling_vision
    server = inkling_serve.Server

    def load_chat(self) -> driver.Chat:
        if not torch.cuda.is_available():
            raise typer.BadParameter("Inkling requires a CUDA GPU")
        return driver.load_chat(inkling_chat, self.checkpoint, self.settings, device=self.device)


class Qwen4(Profile):
    provider = "qwen4"
    vision = qwen4_vision
    server = Qwen4Server

    def load_chat(self) -> driver.Chat:
        revision = qwen4_ref.checkpoint_revision(self.checkpoint)
        return driver.load_chat(
            qwen4_chat, self.checkpoint, self.settings, device=self.device, revision=revision
        )


class Glimmer(Profile):
    provider = "glimmer"
    vision = glimmer_vision
    server = glimmer_serve.GlimmerServer

    def load_chat(self) -> driver.Chat:
        return driver.load_chat(
            glimmer_chat,
            self.checkpoint,
            self.settings,
            device=self.device,
            revision=glimmer_chat.checkpoint_revision(self.checkpoint),
        )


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
    auto_batch: bool = False,
    pi: bool = False,
    kv_cache: KVCache = "auto",
) -> Profile:
    check_model_options(
        model,
        checkpoint,
        backend,
        draft_vocab,
        precision=precision,
        thinking=thinking,
        loops=loops,
        parallel_prefill=parallel_prefill,
        adapter=adapter,
        reasoning_effort=reasoning_effort,
        show_thinking=show_thinking,
        kv_cache=kv_cache,
    )
    if batch_size is not None:
        try:
            batching.batch_driver(model).check_width(batch_size)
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
    device = current_device()
    hw = available_hardware(device)
    spark = hw is not None and hw.gb10
    if model == "qwen4":
        if max_len is None:
            max_len = 32768 if spark else 524288
        model_id = str(checkpoint or (QWEN4_MODEL if precision == "bf16" else qwen4_ref.FP8_MODEL))
        # DFlash-2 is measured faster than MTP on short prompts. Pi's automatic scheduler and
        # draft shortlists need the MTP backend, and on a B200-class GPU MTP is also faster on
        # Pi's own long turns.
        b200 = hw is not None and hw.b200_class
        prefer_dflash = (
            backend is None
            and (spark or (b200 and not pi))
            and checkpoint is None
            and precision != "bf16"
            and not auto_batch
            and draft_vocab is None
        )
        check_options = partial(
            qwen4_chat.check_options,
            model_id,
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
        settings = check_options(
            backend="dflash2" if prefer_dflash else backend or qwen4_chat.DEFAULT_BACKEND
        )
        if prefer_dflash:
            try:
                qwen4_chat.download_assistant()
            # This only fetches files, so any failure (offline, Hub, network, disk) can fall back.
            except Exception as error:  # noqa: BLE001
                driver.console.print(
                    f"DFlash-2 is unavailable, so falling back to MTP: {error!r}",
                    style="yellow",
                    markup=False,
                )
                settings = check_options(backend=qwen4_chat.DEFAULT_BACKEND)
        return Qwen4(model_id, settings, device, batch_size)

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
            tree=(
                checkpoint is None
                and batch_size is None
                and selected == "megakernel-spec"
                and verify_tokens == glimmer_chat.BLOCK
                and kv_cache != "nvfp4"
                and hw is not None
                and (hw.gb10 or hw.b200_class)
            ),
        )
        if checkpoint is not None:
            glimmer_chat.check_checkpoint(checkpoint, settings)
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
