"""Choose an Inkling backend once for the whole conversation."""

import os
from pathlib import Path

import torch
import typer
from attn_gym.warpdrive.examples.inkling_megakernel import chat, serve
from attn_gym.warpdrive.examples.megakernel.chat import (
    Chat,
    ChatOptions,
    check_temperature,
    load_chat,
    quiet_libraries,
)


def options(checkpoint: Path | None, temperature: float) -> ChatOptions:
    check_temperature(temperature)
    backend = "megakernel-spec"
    if checkpoint is not None:
        if not (checkpoint / "config.json").is_file():
            raise typer.BadParameter(f"Missing config.json in {checkpoint}")
        if not (checkpoint / "hf_quant_config.json").is_file():
            backend = "reference"
        elif not (checkpoint / "mtp.safetensors").is_file():
            backend = "megakernel"

    speculative = backend == "megakernel-spec"
    return ChatOptions(
        backend=backend,
        max_len=131072 if checkpoint is None else 40960,
        adapter=serve.PI_ADAPTER if checkpoint is None else None,
        reasoning_effort="high",
        temperature=temperature,
        verify_tokens=4 if speculative else None,
        parallel_prefill=speculative,
    )


def load(checkpoint: Path | None, settings: ChatOptions) -> Chat:
    if not torch.cuda.is_available():
        raise typer.BadParameter("Inkling requires a CUDA GPU")
    if torch.cuda.get_device_capability() == (12, 1):
        os.environ.setdefault("CUTE_DSL_ARCH", "sm_121a")
    quiet_libraries()
    model = serve.MODEL if checkpoint is None else str(checkpoint)
    return load_chat(chat, model, settings)
