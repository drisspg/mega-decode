"""Muse Glimmer BF16 or ModelOpt FP8/NVFP4 chat with batched prefill and optional DFlash speculation."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import typer

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.device import available_hardware

from . import serve

if TYPE_CHECKING:
    from . import ref

REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
NVFP4_MODEL = "nvidia/Muse-Glimmer-30B-NVFP4"
NVFP4_REVISION = "47818374517751c48c55cde2621594926b1888b6"
ASSISTANT = "meta-models/Muse-Glimmer-30B-assistant"
ASSISTANT_REVISION = "c676cce91658f9568aaf264a416211e2782735b7"
MAX_LEN = 131072
BLOCK = 16
CHUNK = 2048


def check_options(options: driver.ChatOptions, *, device: torch.device) -> None:
    driver.check_room(options.max_len)
    if options.max_len > MAX_LEN:
        raise typer.BadParameter(f"Glimmer supports --max-len up to {MAX_LEN}")
    if options.reasoning_effort not in serve.EFFORTS:
        raise typer.BadParameter("Glimmer --reasoning-effort must be low, medium, high or xhigh")
    if options.backend == "megakernel-spec":
        width = options.verify_tokens
        if width is None or not 2 <= width <= BLOCK:
            raise typer.BadParameter(f"Glimmer --verify-tokens must be in 2 .. {BLOCK}")
        if options.max_len <= width:
            raise typer.BadParameter("--max-len must exceed the verify block width")
    elif options.backend != "megakernel":
        raise typer.BadParameter("Glimmer requires megakernel or megakernel-spec")
    elif options.verify_tokens is not None:
        raise typer.BadParameter("--verify-tokens requires megakernel-spec")
    hw = available_hardware(device)
    if hw is None or not (hw.tcgen05 or hw.gb10):
        raise typer.BadParameter("Glimmer requires SM100, SM103 or SM121 (DGX Spark)")


def check_checkpoint(checkpoint: Path) -> None:
    """Reject a local checkpoint's unsupported quantization before loading anything."""
    from .modelopt import checkpoint_recipes

    try:
        checkpoint_recipes(json.loads((checkpoint / "config.json").read_text()))
    except (OSError, TypeError, ValueError) as error:  # unreadable, malformed or unsupported
        raise typer.BadParameter(str(error), param_hint="--checkpoint") from None


def checkpoint_revision(model: str) -> str:
    return NVFP4_REVISION if model == NVFP4_MODEL else REVISION


def checkpoint_dir(
    model: str, tqdm_class: type | None = None, *, revision: str, options: driver.ChatOptions
) -> Path:
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model,
            revision=revision,
            tqdm_class=tqdm_class,
            allow_patterns=["*.json", "*.safetensors", "chat_template.jinja"],
        )
    )


@torch.no_grad()
def prefill(
    weights: "ref.Weights",
    cache: "ref.Cache",
    ids: list[int],
    start: int,
    *,
    chunk_size: int,
    taps: tuple[int, ...],
    commit: Callable[[torch.Tensor, torch.Tensor], None] | None,
) -> torch.Tensor:
    """Fill one history, committing every tapped row but returning only the final logits."""
    from . import ref

    if not ids or start < 0 or start + len(ids) > cache.max_len:
        raise ValueError("expected a nonempty Glimmer prompt suffix within the cache")
    tokens = torch.tensor(ids, device=weights.embed.device, dtype=torch.long)
    for chunk in tokens.split(chunk_size):
        logits, features = ref.forward_tokens(
            weights, cache, chunk, start, taps=taps, last_only=True
        )
        end = start + len(chunk)
        if commit is not None:
            commit(features, torch.arange(start, end, device=tokens.device))
        start = end
    return logits[0]


class GlimmerChatModel:
    def __init__(self, checkpoint: Path, options: driver.ChatOptions, *, device: torch.device):
        from transformers import AutoTokenizer

        from . import ref
        from .layer import b200_block
        from .runner import Target

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.stops = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot|>")}
        self.effort = options.reasoning_effort
        self.max_len = options.max_len
        self.label = f"the {options.backend} backend"
        self.weights = ref.load_weights(
            checkpoint,
            device=device,
            pack_if=partial(b200_block, tokens=options.verify_tokens or 1, device=device),
        )
        self.device = self.weights.embed.device
        self.cache = ref.Cache.empty(self.weights.config, self.max_len, device=self.device)
        self.drafter = None
        if options.backend == "megakernel-spec":
            from .dflash import DFlash

            assistant = checkpoint / "assistant"
            if not assistant.is_dir():
                assistant = driver.download(
                    ASSISTANT,
                    partial(checkpoint_dir, revision=ASSISTANT_REVISION, options=options),
                )
            self.drafter = DFlash(assistant, self.weights, self.max_len, options.verify_tokens)
            self.target = target = Target(
                self.weights, self.cache, options.verify_tokens, self.drafter.taps
            )
            self.backend = driver.SpecBackend(
                target,
                self.drafter,
                max_replay_steps=1,
                compile_accept=target.fast_head,
                greedy_target=partial(target, greedy=True) if target.vocab is not None else None,
                kernel_sources=(target.kernels, self.drafter.kernels),
            )
        else:
            self.backend = self.target = Target(self.weights, self.cache)

    @property
    def long_prefix(self) -> int | None:
        # A run's first fed position is its block's start, which the split decision tests.
        return self.target.layers.split_from

    def use_long(self, long: bool) -> None:
        self.target.layers.split = long

    @property
    def prefill_chunk(self) -> int:
        """``prefill`` feeds a prompt suffix in pieces of this many tokens from its start."""
        return CHUNK

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        return prefill(
            self.weights,
            self.cache,
            ids,
            start,
            chunk_size=self.prefill_chunk,
            taps=self.target.taps,
            commit=self.drafter.commit if self.drafter is not None else None,
        )

    def warm_prefill(self) -> torch.Tensor:
        return self.prefill([0] * min(self.max_len, 32), 0)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return serve.prompt_ids(self.tokenizer, messages, self.effort)

    def assistant_message(self, ids: list[int]) -> dict:
        return serve.assistant_message(self.tokenizer, ids, self.effort)

    def reply_decoder(self):
        parser = serve.ReplyParser(self.tokenizer)

        def decode(ids: list[int], final: bool) -> str:
            deltas = parser.parse(ids)
            if final:
                deltas.extend(parser.finish())
            return "".join(delta.get("content", "") for delta in deltas)

        return decode


def load_chat_model(
    checkpoint: Path, options: driver.ChatOptions, *, device: torch.device
) -> GlimmerChatModel:
    return GlimmerChatModel(checkpoint, options, device=device)
