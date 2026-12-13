"""Select a checkpoint, decode backend and matching chat/server driver for a conversation."""

import os
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Literal

import torch
import typer
from attn_gym.warpdrive.examples.inkling_megakernel import chat as inkling_chat
from attn_gym.warpdrive.examples.inkling_megakernel import serve as inkling_serve
from attn_gym.warpdrive.examples.megakernel import chat as inkling_driver

from .megakernel import chat as driver
from .megakernel import serve
from .qwen4 import chat as qwen4_chat
from .qwen4.serve import MODEL as QWEN4_MODEL
from .qwen4.serve import Qwen4Server

Model = Literal["inkling", "qwen4"]
Backend = Literal["megakernel", "megakernel-spec"]


@dataclass(frozen=True)
class Inkling:
    checkpoint: str
    settings: inkling_driver.ChatOptions
    provider = "inkling"
    pi_thinking = "high"

    def generate(self, prompt: str, max_tokens: int) -> None:
        inkling_driver.run_turn(self.load(), prompt, max_tokens, self.settings.temperature)

    def load(self) -> inkling_driver.Chat:
        if not torch.cuda.is_available():
            raise typer.BadParameter("Inkling requires a CUDA GPU")
        if torch.cuda.get_device_capability() == (12, 1):
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_121a")
        inkling_driver.quiet_libraries()
        return inkling_driver.load_chat(inkling_chat, self.checkpoint, self.settings)

    def handler(self) -> type[BaseHTTPRequestHandler]:
        session = inkling_serve.Server(self.load(), self.settings.temperature)
        return inkling_serve.make_handler(session)


@dataclass(frozen=True)
class Qwen4:
    checkpoint: str
    settings: driver.ChatOptions
    provider = "qwen4"
    pi_thinking = "off"

    def generate(self, prompt: str, max_tokens: int) -> None:
        driver.run_turn(self.load(), prompt, max_tokens, self.settings.temperature)

    def load(self) -> driver.Chat:
        driver.quiet_libraries()
        return driver.load_chat(
            qwen4_chat, self.checkpoint, self.settings, revision=qwen4_chat.CHECKPOINT_REVISION
        )

    def handler(self) -> type[BaseHTTPRequestHandler]:
        return serve.make_handler(Qwen4Server(self.load(), self.settings.temperature))


def profile(
    model: Model,
    checkpoint: Path | None = None,
    temperature: float | None = None,
    backend: Backend | None = None,
    draft_vocab: Path | None = None,
    *,
    max_len: int | None = None,
    verify_tokens: int | None = None,
    thinking: bool | None = None,
) -> Inkling | Qwen4:
    if checkpoint is not None and not (checkpoint / "config.json").is_file():
        raise typer.BadParameter(f"Missing config.json in {checkpoint}", param_hint="--checkpoint")
    if model == "qwen4":
        model_id = str(checkpoint or QWEN4_MODEL)
        settings = qwen4_chat.check_options(
            model_id,
            backend=backend or qwen4_chat.DEFAULT_BACKEND,
            max_len=524288 if max_len is None else max_len,
            temperature=0.0 if temperature is None else temperature,
            thinking=bool(thinking),
            verify_tokens=verify_tokens,
            draft_vocab=draft_vocab,
        )
        return Qwen4(model_id, settings)

    for name, value in (
        ("--backend", backend),
        ("--draft-vocab", draft_vocab),
        ("--max-len", max_len),
        ("--verify-tokens", verify_tokens),
        ("--thinking", thinking),
    ):
        if value is not None:
            raise typer.BadParameter(f"{name} applies only to --model qwen4")
    temperature = 1.0 if temperature is None else temperature
    inkling_driver.check_temperature(temperature)
    inkling_backend = "megakernel-spec"
    if checkpoint is not None:
        if not (checkpoint / "hf_quant_config.json").is_file():
            inkling_backend = "reference"
        elif not (checkpoint / "mtp.safetensors").is_file():
            inkling_backend = "megakernel"
    speculative = inkling_backend == "megakernel-spec"
    settings = inkling_driver.ChatOptions(
        backend=inkling_backend,
        max_len=131072 if checkpoint is None else 40960,
        adapter=inkling_serve.PI_ADAPTER if checkpoint is None else None,
        reasoning_effort="high",
        temperature=temperature,
        verify_tokens=4 if speculative else None,
        parallel_prefill=speculative,
    )
    return Inkling(str(checkpoint or inkling_serve.MODEL), settings)
