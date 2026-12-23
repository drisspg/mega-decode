"""Muse Glimmer BF16 or ModelOpt FP8/NVFP4 chat with batched prefill and optional DFlash speculation."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import typer

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.checkpoint import snapshot_dir
from mega_decode.megakernel.device import available_hardware
from mega_decode.megakernel.dynamic import DynamicPool, Reserve
from mega_decode.megakernel.paging import current_pool

from . import serve
from .prefill_config import CAPACITY

if TYPE_CHECKING:
    from . import ref

REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
NVFP4_MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
NVFP4_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
ASSISTANT = "meta-models/Muse-Glimmer-1.5-30B-assistant"
ASSISTANT_REVISION = "f8417c127ef82fd30337acd210ea2a89c9f9f65c"
NVFP4_ASSISTANT = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
NVFP4_ASSISTANT_REVISION = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
DEFAULT_MAX_LEN = 131072
MAX_LEN = 1048576
BLOCK = 16
CHUNK = CAPACITY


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


LEGACY = (
    "Muse Glimmer 1.0 is not supported; use Muse Glimmer 1.5: "
    f"{serve.MODEL} (--precision bf16), {NVFP4_MODEL} (--precision nvfp4) or a --checkpoint of "
    "either"
)
LEGACY_ASSISTANT = "MuseGlimmerAssistantModel"  # Glimmer 1.0's drafter, before DFlash-2


def chat_template(checkpoint: Path) -> str | None:
    """The chat template the checkpoint's tokenizer loads, if it ships one."""
    template = checkpoint / "chat_template.jinja"
    if template.is_file():
        return template.read_text()
    tokenizer = checkpoint / "tokenizer_config.json"
    found = json.loads(tokenizer.read_text()).get("chat_template") if tokenizer.is_file() else None
    return found if isinstance(found, str) else None


def check_checkpoint(
    checkpoint: Path, options: driver.ChatOptions
) -> tuple["ref.Checkpoint", str]:
    """A target checkpoint's metadata and cache format, once it has shown, before any weights
    load, that it can serve ``options``: a supported quantization
    (``modelopt.checkpoint_recipes``) and generation, a chat template that takes the reasoning
    effort, the capacity, a --kv-cache it was trained for (``kv_format``) and, to speculate,
    an assistant/ that drafts for it."""
    from . import ref

    try:
        target = ref.Checkpoint.read(checkpoint)
        template = chat_template(checkpoint)
    except (OSError, TypeError, ValueError) as error:  # unreadable, malformed or unsupported
        raise typer.BadParameter(str(error), param_hint="--checkpoint") from None
    if target.legacy:
        raise typer.BadParameter(LEGACY, param_hint="--checkpoint")
    if template is not None and "reasoning_effort" not in template:
        # Glimmer 1.0's template reads reasoning_strength, and so would ignore the effort.
        raise typer.BadParameter(
            f"{LEGACY}: its chat template takes reasoning_strength"
            if "reasoning_strength" in template
            else "its chat template does not take reasoning_effort",
            param_hint="--checkpoint",
        )
    declared = target.config.max_position_embeddings
    if options.max_len > declared:
        raise typer.BadParameter(
            f"{checkpoint} holds up to {declared} positions", param_hint="--max-len"
        )
    kv = kv_format(target, options.kv_cache)
    assistant = checkpoint / "assistant"
    if options.backend == "megakernel-spec" and assistant.is_dir():
        check_assistant(assistant, target.config, options)
    return target, kv


def check_assistant(
    assistant: Path, target: "ref.MuseGlimmerTextConfig", options: driver.ChatOptions
) -> None:
    """Reject an assistant that cannot draft for ``target`` with ``options`` before any
    weights load."""
    from .dflash import DFlash2Config

    try:
        metadata = json.loads((assistant / "config.json").read_text())
        if isinstance(metadata, dict) and LEGACY_ASSISTANT in (
            metadata.get("architectures") or ()
        ):
            raise ValueError(f"{LEGACY}: it is a {LEGACY_ASSISTANT}, not a DFlash2DraftModel")
        config = DFlash2Config.from_dict(metadata)
        config.validate()
        config.check_target(target, options.max_len, options.verify_tokens)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise typer.BadParameter(f"{assistant}: {error}", param_hint="--checkpoint") from None


def check_vocabulary(tokenizer, config: "ref.MuseGlimmerTextConfig") -> None:
    """Token ids address embedding rows with no bounds check on the device, so every id the
    tokenizer can produce needs a row."""
    top = max(tokenizer.get_vocab().values())
    if top >= config.vocab_size:
        raise typer.BadParameter(
            f"the tokenizer's id {top} has no row in the {config.vocab_size}-row embedding",
            param_hint="--checkpoint",
        )


def kv_format(checkpoint: "ref.Checkpoint", kv_cache: str) -> str:
    """What the target's cache stores for --kv-cache. ``auto`` keeps the serving default of the
    NVFP4 package, BF16; ``nvfp4`` needs NVFP4 weights (``ref.Checkpoint.precision``) trained
    for it (``modelopt.kv_cache_spec``): BF16 or FP8 weights were not, whatever spec lies beside
    them."""
    if kv_cache != "nvfp4":
        return "bf16"
    from .modelopt import KV_SPEC, kv_cache_spec

    try:
        declared = kv_cache_spec(checkpoint.path, checkpoint.config)
    except (OSError, TypeError, ValueError) as error:
        raise typer.BadParameter(str(error), param_hint="--kv-cache") from None
    if checkpoint.precision != "nvfp4":
        raise typer.BadParameter(
            f"nvfp4 needs NVFP4 weights, and this checkpoint's text projections are "
            f"{checkpoint.precision}",
            param_hint="--kv-cache",
        )
    if declared != "nvfp4":
        raise typer.BadParameter(
            f"nvfp4 needs a checkpoint whose {KV_SPEC} declares an NVFP4 KV cache",
            param_hint="--kv-cache",
        )
    return declared


def checkpoint_revision(model: str) -> str:
    return NVFP4_REVISION if model == NVFP4_MODEL else REVISION


def checkpoint_dir(
    model: str, tqdm_class: type | None = None, *, revision: str, options: driver.ChatOptions
) -> Path:
    return snapshot_dir(
        model,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "chat_template.jinja"],
        tqdm_class=tqdm_class,
    )


class GlimmerChatModel:
    def __init__(self, checkpoint: Path, options: driver.ChatOptions, *, device: torch.device):
        from transformers import AutoTokenizer

        from . import prefill, ref, vision
        from .layer import b200_block
        from .runner import GlimmerStep, GlimmerTreeStep, Target

        package, kv = check_checkpoint(checkpoint, options)
        assistant = checkpoint / "assistant"
        if options.backend == "megakernel-spec" and not assistant.is_dir():
            repo, revision = (
                (NVFP4_ASSISTANT, NVFP4_ASSISTANT_REVISION)
                if package.precision == "nvfp4"
                else (ASSISTANT, ASSISTANT_REVISION)
            )
            assistant = driver.download(
                repo, partial(checkpoint_dir, revision=revision, options=options)
            )
            check_assistant(assistant, package.config, options)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        check_vocabulary(self.tokenizer, package.config)
        self.stops = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot|>")}
        self.effort = options.reasoning_effort
        self.max_len = options.max_len
        self.label = f"the {options.backend} backend"
        self.weights = ref.load_weights(
            package,
            device=device,
            pack_if=partial(b200_block, tokens=options.verify_tokens or 1, device=device),
        )
        self.device = self.weights.embed.device
        if reason := vision.unsupported(checkpoint):
            driver.console.print(f"Glimmer images: off ({reason})", markup=False)
        else:
            self.weights = replace(self.weights, images=vision.Images(checkpoint, self.device))
        self.cache = ref.Cache.empty(self.weights.config, self.max_len, device=self.device, kv=kv)
        self.drafter = None
        if options.backend == "megakernel-spec":
            from .dflash import DFlash

            self.drafter = DFlash(assistant, self.weights, self.max_len, options.verify_tokens)
            self.target = target = Target(
                self.weights,
                self.cache,
                options.verify_tokens,
                self.drafter.taps,
                prefill_binding=prefill.for_serving(self.weights, self.drafter.weights, kv=kv),
            )
            tree = GlimmerTreeStep(target, self.drafter) if options.tree else None
            sources = (target.kernels, self.drafter.kernels)
            if tree is not None:
                sources += (tree.kernels,)
            self.backend = driver.SpecBackend(
                target,
                self.drafter,
                max_replay_steps=1,
                step_type=GlimmerStep,
                kernel_sources=sources,
            )
            self.backend.decode.tree = tree
        else:
            self.backend = self.target = Target(
                self.weights,
                self.cache,
                prefill_binding=prefill.for_serving(self.weights, None, kv=kv),
            )

        self.prefill_slot = self.target.prefill_binding.capture(
            self.cache,
            self.drafter.cache if self.drafter is not None else None,
            chunk_size=self.prefill_chunk,
            overlap=self.independent_prefill,
        )

    @property
    def independent_prefill(self) -> bool:
        # The loading thread primes FA4 and all prefill binaries before any
        # worker can launch. GB10 shares its memory with CPU workers.
        return self.drafter is not None and self.target.fast_head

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

    def prefill(
        self, ids: list[int], start: int, *, reserve: Reserve | None = None
    ) -> torch.Tensor:
        draft_cache = self.drafter.cache if self.drafter is not None else None
        return self.prefill_slot.prefill(
            self.cache, ids, start, draft_cache=draft_cache, reserve=reserve
        )

    def warm_prefill(self) -> torch.Tensor:
        from . import prefill

        chunk = min(self.prefill_chunk, self.max_len)
        # Resume past the sliding window when possible. Short suffixes also select
        # small-index BF16 embedding and, without Warpdrive projections, the small
        # NVFP4 projection tile.
        short = min(15, self.max_len - 2)
        start = min(chunk, self.max_len - short - 1)
        pool = current_pool.get()
        if isinstance(pool, DynamicPool):
            # Dynamic pages back only each slot's first 64 positions until it grows.
            pool.ensure_all(start + short + 1)
        for rows in prefill.warmup_chunks(self.target.prefill_binding, chunk):
            self.prefill([0] * rows, 0)
        self.prefill([0] * short, start)
        return self.prefill([0], start + short)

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
