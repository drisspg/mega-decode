"""Qwen4-35B-A3B chat. The production megakernels replay short text prompts; longer prompts
and the developer backends use token-batched prefill. Decode backends:

- ``megakernel`` (SM100, SM103 and GB10): cooperative layer fusion over the oracle's
  position-indexed caches in CUDA graphs. ``visit`` forces one cooperative launch per layer;
  ``staged`` runs the same model with stream-ordered stage kernels. Their GEMV reductions
  can produce different greedy tokens from torch on close logits;
- ``spark``: chunked batched prefill and graphed single-token PyTorch decode on GB10;
- ``torch``: ``fast.decode_step``, captured by the chat's CUDA graphs. Its grouped expert
  GEMMs are capturable on SM90-SM110 only (elsewhere ``grouped_mm`` syncs);
- ``spec-torch``: speculative decoding with the checkpoint's MTP head, a captured torch
  verify block (``--verify-tokens``) and device-side acceptance.
  Like ``torch`` it requires SM90–SM110. Near ties may round differently than in one-token decode;
- ``megakernel-spec`` (default): sampled or greedy block verification on SM100, SM103 and GB10,
  one MTP draft/verify/accept step per graph replay. ``--draft-vocab`` restricts MTP to a JSON array of IDs;
  verification always uses the full vocabulary. Like ``spec-torch``, its greedy decisions
  are in block-forward rounding;
- ``dflash2``: RadixArk parallel proposals, checked against greedy or sampled target tokens;
- ``reference``: eager oracle steps (a host sync per step).

Both pinned checkpoints sample by default. The MTP backends use rejection sampling
with the filtered draft and target distributions; ``--temperature 0`` selects greedy decode.

    python -m mega_decode.qwen4.chat --backend reference --prompt Hi
"""

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import Command, check_arguments
from mega_decode.options import QWEN4_BACKEND as DEFAULT_BACKEND
from mega_decode.options import QWEN4_MODEL as MODEL
from mega_decode.options import SUPPORTED_MODELS, Qwen4Backend

app = typer.Typer(
    add_completion=False,
    rich_markup_mode=None,
    help="Qwen4 developer CLI; all decode backends.",
)


@app.command(cls=Command)
def main(
    model: str = typer.Option(MODEL, help=f"the model: {SUPPORTED_MODELS}"),
    revision: str | None = typer.Option(None, help="Hub revision for config and weights"),
    backend: Annotated[Qwen4Backend, typer.Option(help="decode backend")] = DEFAULT_BACKEND,
    max_len: int = typer.Option(4096, help="cache capacity (tokens)"),
    max_new_tokens: int | None = typer.Option(
        None, help="cap on tokens per reply; default: until a stop token or full caches"
    ),
    temperature: float | None = typer.Option(
        None, min=0, help="0: greedy; otherwise sample (checkpoint default)."
    ),
    top_k: int | None = typer.Option(
        None, help="Top-k filter before top-p (0: off; default: checkpoint)."
    ),
    top_p: float | None = typer.Option(
        None, help="Nucleus probability (1: off; default: checkpoint)."
    ),
    thinking: bool = typer.Option(False, help="Qwen4 thinking mode"),
    verify_tokens: int | None = typer.Option(None, help="verify block size (anchor + drafts)"),
    draft_vocab: Annotated[Path | None, typer.Option(help="MTP draft IDs as a JSON array")] = None,
    prompt: str | None = typer.Option(None, help="answer one prompt and exit"),
):
    driver.quiet_libraries()
    if revision is None:
        revision = ref.checkpoint_revision(model)
    device = current_device()
    options = check_options(
        model,
        backend,
        max_len,
        temperature,
        thinking,
        verify_tokens,
        draft_vocab,
        top_k=top_k,
        top_p=top_p,
        revision=revision,
        device=device,
    )
    family = driver.family_module(model, revision=revision)
    chat = driver.load_chat(family, model, options, device=device, revision=revision)
    if prompt is not None:
        driver.run_turn(chat, prompt, max_new_tokens, options.sampling)
        return
    driver.run_chat(chat, model, max_new_tokens, options.sampling)


if __name__ == "__main__":
    check_arguments(app)  # --help and mistyped options exit here, before the slow imports

import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.chat import SYNC_EVERY, ChatOptions
from mega_decode.megakernel.device import (
    available_hardware,
    capture_graph,
    current_device,
    hardware,
)
from mega_decode.megakernel.dynamic import DynamicPool, mark_append_only
from mega_decode.megakernel.paging import current_pool
from mega_decode.megakernel.vision import has_images
from mega_decode.qwen4 import dflash, fast, geometry, mtp, prefill, ref, spec, vision
from mega_decode.qwen4.serve import ReplyTextDecoder


class Reference:
    """Eager reference decode with batched BF16 prefill (GDN state saved at chunk tips)."""

    capturable = False
    prefill_context: mtp.MTPDrafter | dflash.DFlash | None = None

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        self.weights, self.cache = weights, cache
        self.gb10 = weights.embed.is_cuda and hardware(weights.embed.device).gb10

    def expert_kernels(self) -> list[tuple]:
        if not self.gb10:
            return []
        arch = hardware(self.weights.embed.device).gpu_arch
        return prefill.prefill_moe.kernels(self.weights.layers[0].moe, arch)

    def kernels(self) -> list[tuple]:
        return self.expert_kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return ref.forward_tokens(self.weights, token, int(pos.item()), self.cache)

    def batched_prefill(self, ids: list[int], start: int) -> torch.Tensor:
        context = self.prefill_context
        commit = context.prefill_commit if context is not None else None
        return prefill.prefill_prompt(
            self.weights,
            self.cache,
            ids,
            start,
            commit,
            kernels=prefill.SPARK_KERNELS if self.gb10 else prefill.KERNELS,
            chunk_size=prefill.SPARK_CHUNK if self.gb10 else prefill.CHUNK,
            taps=dflash.TAPS if isinstance(context, dflash.DFlash) else (),
        )

    prefill = batched_prefill


def check_grouped_mm(device: torch.device) -> None:
    hw = available_hardware(device)
    if hw is None or not 9 <= hw.capability[0] <= 11:
        raise ValueError("the torch backend's grouped_mm is capturable on SM90-SM110 only")


class Torch(Reference):
    capturable = True

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        check_grouped_mm(weights.embed.device)
        super().__init__(weights, cache)

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return fast.decode_step(self.weights, token, pos, self.cache)


class Spark(Reference):
    """Keep grouped GEMMs outside capture on GB10."""

    capturable = True
    max_replay_steps = 1
    decode_kernels = ref.Kernels(moe=fast.gathered_moe)

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return ref.forward_tokens(
            self.weights, token, pos, self.cache, kernels=self.decode_kernels
        )


class SpecBackend(driver.SpecBackend):
    """Verify-block width selection shared by the speculative backends."""

    default_verify_tokens: int

    @classmethod
    def verify_tokens(cls, value: int | None) -> int:
        width = cls.default_verify_tokens if value is None else value
        geometry.check_verify_tokens(width)
        return width


class SpecTorch(SpecBackend, Torch):
    """Block decoding. Prefill (including rewound turns) restores both models' caches."""

    default_verify_tokens = geometry.MAX_VERIFY_TOKENS

    def __init__(
        self,
        weights: ref.Qwen4Weights,
        cache: ref.Qwen4Cache,
        draft_weights: mtp.MTPWeights,
        tokens_per_step: int | None = None,
    ):
        width = self.verify_tokens(tokens_per_step)
        target = fast.TorchTargetBlock(weights, cache, width)
        drafter = mtp.MTPDrafter(draft_weights, cache.tokens, width - 1, kernels=fast.FAST)
        super().__init__(target, drafter, weights=weights, cache=cache)
        self.prefill_context = drafter


class StepPrefill(Reference):
    """Feed known tokens through a fixed-width CUDA graph without proposing or sampling."""

    # GB200 crossovers with a 256-token cached prefix: examples/qwen4_prefill_gb200.json.
    BATCH_PREFILL_MIN_TOKENS: int
    reserve_steps: Callable[[int], None]

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, width: int):
        super().__init__(weights, cache)
        if self.gb10:
            # On GB10 replay at most two blocks (see docs/models/qwen4.md).
            self.BATCH_PREFILL_MIN_TOKENS = min(self.BATCH_PREFILL_MIN_TOKENS, 2 * width + 1)
        self.prompt_tokens = cache.tokens.new_zeros(width)
        self.prompt_pos = cache.tokens.new_zeros(1, dtype=torch.int32)
        self.prompt_graph: tuple[torch.cuda.CUDAGraph, torch.Tensor] | None = None

    def _prompt_step(self) -> torch.Tensor:
        return self.step(self.prompt_tokens, self.prompt_pos).view(1, -1)

    @torch.no_grad()
    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        count, width = len(ids), self.prompt_tokens.numel()
        padding = -count % width
        # Padded verify rows are like rejected drafts: causal, overwritten before use, but
        # they still need physical cache slots. The batched path never needs that extra room.
        if not (
            0 < count < self.BATCH_PREFILL_MIN_TOKENS
            and 0 <= start
            and start + count + padding <= self.cache.max_len
            and not has_images(ids)
        ):
            return self.batched_prefill(ids, start)
        if start == 0:
            self.cache.mrope.zero_()
        blocks = self.prompt_tokens.new_tensor(ids + [ids[-1]] * padding).view(-1, width)
        self.reserve_steps(len(blocks) + (2 if self.prompt_graph is None else 0))
        for i, block in enumerate(blocks.unbind()):
            self.prompt_tokens.copy_(block)
            self.prompt_pos.fill_(start + i * width)
            if self.prompt_graph is None:
                # Also safe on an unprepared, live prefix: warm-up rewrites this first block
                # at its real position, without touching the preceding recurrence/feature.
                self.prompt_graph = capture_graph(
                    blocks.device, self._prompt_step, self._prompt_step
                )
            graph, logits = self.prompt_graph
            graph.replay()
        return logits[width - padding - 1].clone()  # independent of the next replay


class Megakernel(StepPrefill):
    capturable = True
    BATCH_PREFILL_MIN_TOKENS = 48

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, *, layer_mode=None):
        # Other backends don't need the cooperative decode kernels.
        from mega_decode.qwen4.runner import Qwen4Megakernel

        super().__init__(weights, cache, 1)
        self.runner = Qwen4Megakernel(weights, cache, layer_mode=layer_mode)
        if any(mode != "halves" for mode in self.runner.layer_modes):  # unmeasured schedules
            self.BATCH_PREFILL_MIN_TOKENS = 0
        if self.runner.epochs is not None:
            self.reserve_steps = self.runner.epochs.reserve_steps

    def kernels(self) -> list[tuple]:
        return self.runner.kernels() + self.expert_kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.runner.step(token, pos)


class BlockSpec(SpecBackend, StepPrefill):
    BATCH_PREFILL_MIN_TOKENS = 96

    def _prompt_step(self) -> torch.Tensor:
        logits, features = self.target(self.prompt_tokens, self.prompt_pos)
        self.drafter.commit(features, (self.prompt_pos + self.target.offsets).long())
        return logits


class MegakernelSpec(BlockSpec):
    """Capture draft, block verify and device acceptance together; stream after every step."""

    default_verify_tokens = 3  # Two drafts repay the sequential MTP head on the chat workload.

    def __init__(
        self,
        weights: ref.Qwen4Weights,
        cache: ref.Qwen4Cache,
        draft_weights: mtp.MTPWeights,
        tokens_per_step: int | None = None,
        *,
        draft_token_ids: Sequence[int] | None = None,
    ):
        from mega_decode.megakernel.launch import LaunchEpochs
        from mega_decode.qwen4.block import BlockTarget
        from mega_decode.qwen4.mtp_kernel import MTPMegakernel

        width = self.verify_tokens(tokens_per_step)
        target = BlockTarget(weights, cache, width)
        drafter = MTPMegakernel(
            draft_weights, cache.tokens, width - 1, draft_token_ids=draft_token_ids
        )
        super().__init__(
            target,
            drafter,
            max_replay_steps=1,
            compile_accept=True,
            kernel_sources=(target.kernels, drafter.kernels, self.expert_kernels),
            weights=weights,
            cache=cache,
            width=width,
        )
        self.prefill_context = drafter.context
        self.reserve_steps = LaunchEpochs(
            (drafter.attention.launch, drafter.mlp.launch),
            drafter.num_drafts,
            generations=target.generations,
            scratch=target.epoch_scratch(),
        ).reserve_steps


class DFlashSpec(BlockSpec):
    """One RadixArk proposal and one or two target passes per replay."""

    default_verify_tokens = 4

    @classmethod
    def verify_tokens(cls, value: int | None) -> int:
        width = cls.default_verify_tokens if value is None else value
        if type(width) is not int or width not in geometry.SOLO_BLOCK_ROWS:
            raise ValueError(f"DFlash2 verify tokens must be 2, 3, 4 or 8, got {width}")
        return width

    def __init__(
        self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, tokens_per_step: int | None
    ):
        from mega_decode.megakernel.launch import LaunchEpochs
        from mega_decode.qwen4.block import BlockTarget, DoubleBlock

        width = self.verify_tokens(tokens_per_step)
        drafter = dflash.DFlash(weights, width - 1)
        split = width == 8 and not hardware(weights.embed.device).b200_class
        block = BlockTarget(weights, cache, width // 2 if split else width, taps=dflash.TAPS)
        target = DoubleBlock(block) if split else block
        super().__init__(
            target,
            drafter,
            max_replay_steps=1,
            compile_accept=True,
            kernel_sources=(block.kernels, drafter.kernels, self.expert_kernels),
            weights=weights,
            cache=cache,
            width=width,
        )
        self.prefill_context = drafter
        self.passes = width // block.tokens
        self.epochs = LaunchEpochs(
            (), 1, generations=block.generations, scratch=block.epoch_scratch()
        )

    def reserve_steps(self, steps: int) -> None:
        self.epochs.reserve_steps(steps * self.passes)


SPEC_BACKENDS = {"spec-torch": SpecTorch, "megakernel-spec": MegakernelSpec, "dflash2": DFlashSpec}
BACKENDS = {
    **SPEC_BACKENDS,
    "reference": Reference,
    "torch": Torch,
    "spark": Spark,
    "megakernel": Megakernel,
    "staged": partial(Megakernel, layer_mode="staged"),
    "visit": partial(Megakernel, layer_mode="visit"),
}


def checkpoint_dir(
    path_or_repo: str | Path,
    tqdm_class: type | None = None,
    *,
    options: ChatOptions,
    revision: str | None = None,
) -> Path:
    # All Qwen4 backends use the same checkpoint files. DFlash-2's assistant is a second repo:
    # fetch it now, not after loading the target.
    if options.backend == "dflash2":
        download_assistant()
    return ref.checkpoint_dir(path_or_repo, tqdm_class, revision=revision)


def download_assistant() -> Path:
    """DFlash-2's local directory. Raises ``LocalEntryNotFoundError`` when files are missing: offline,
    the Hub client can return an interrupted download as it is."""
    folder = driver.download(dflash.MODEL, partial(ref.checkpoint_dir, revision=dflash.REVISION))
    for name in ("config.json", "model.safetensors"):
        if not (folder / name).is_file():
            raise LocalEntryNotFoundError(f"{dflash.MODEL} is only partly downloaded: no {name}")
    return folder


def read_draft_vocab(path: Path, model: str, revision: str) -> tuple[int, ...]:
    try:
        ids = json.loads(path.read_text())
        if not isinstance(ids, list):
            raise typer.BadParameter(
                "expected a JSON array of token IDs", param_hint="--draft-vocab"
            )
        vocab_size = ref.Qwen4Config.vocab_size
        if (
            Path(model).exists()
            or model not in (MODEL, ref.FP8_MODEL)
            or revision != ref.checkpoint_revision(model)
        ):
            config = driver.model_config(model, revision=revision)
            text = config.get("text_config", config)
            vocab_size = text.get("vocab_size") if isinstance(text, dict) else None
            if type(vocab_size) is not int or vocab_size <= 0:
                raise typer.BadParameter(
                    "config.json needs a positive integer vocab_size", param_hint="--model"
                )
        mtp.check_draft_token_ids(ids, vocab_size)
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error), param_hint="--draft-vocab") from error
    return tuple(ids)


def checkpoint_sampling(model: str, revision: str) -> driver.Sampling:
    """Read the checkpoint's generation policy; a missing file retains greedy decoding."""
    filename = "generation_config.json"
    try:
        config = driver.checkpoint_json(model, filename, revision=revision)
        if config is None:
            return driver.Sampling()
        # HF generate fills both missing and null fields from its generation defaults.
        data = {key: value for key, value in config.items() if value is not None}
        do_sample = data.get("do_sample", False)
        if not isinstance(do_sample, bool):
            raise TypeError("do_sample must be a boolean")
        sampling = driver.check_sampling(
            driver.Sampling(
                data.get("temperature", 1.0), data.get("top_k", 50), data.get("top_p", 1.0)
            )
        )
        if do_sample and sampling.temperature <= 0:
            raise ValueError("temperature must be positive when do_sample is true")
        if sampling.temperature < 0:
            raise ValueError("temperature must be nonnegative")
        return sampling if do_sample else sampling._replace(temperature=0.0)
    except (OSError, TypeError, ValueError, typer.BadParameter) as error:
        raise typer.BadParameter(f"{filename} in {model!r}: {error}") from error


def check_options(
    model: str,
    backend: str,
    max_len: int,
    temperature: float | None,
    thinking: bool,
    verify_tokens: int | None,
    draft_vocab: Path | None,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
    revision: str | None = None,
    device: torch.device,
) -> ChatOptions:
    """Validate the CLI inputs for ``device`` before downloading or loading the checkpoint
    weights."""

    def with_overrides(defaults: driver.Sampling) -> driver.Sampling:
        return driver.check_sampling(
            driver.Sampling(
                defaults.temperature if temperature is None else temperature,
                defaults.top_k if top_k is None else top_k,
                defaults.top_p if top_p is None else top_p,
            )
        )

    if revision is None:
        revision = ref.checkpoint_revision(model)
    driver.check_room(max_len)
    sampling = with_overrides(driver.Sampling())
    if backend not in BACKENDS:
        raise typer.BadParameter(f"Qwen4 backends: {sorted(BACKENDS)}, got {backend!r}")
    draft_ids = None
    if draft_vocab is not None:
        if backend != "megakernel-spec":
            raise typer.BadParameter("--draft-vocab applies only to megakernel-spec")
        draft_ids = read_draft_vocab(draft_vocab, model, revision)
    if backend in SPEC_BACKENDS:
        try:
            SPEC_BACKENDS[backend].verify_tokens(verify_tokens)
            if backend == "spec-torch":
                check_grouped_mm(device)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    elif verify_tokens is not None:
        raise typer.BadParameter("--verify-tokens applies to speculative backends only")
    group = ref.Qwen4Config.index_group
    if backend in {"megakernel", "megakernel-spec", "dflash2", "visit", "staged"}:
        try:
            geometry.check_capacity(max_len, group)
            geometry.check_device(device)
            if backend in {"visit", "staged"} and not hardware(device).tcgen05:
                raise ValueError(f"{backend} requires SM100 or SM103")
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    else:
        if backend == "spark":
            hw = available_hardware(device)
            if hw is None or not hw.gb10:
                raise typer.BadParameter("the spark backend requires a GB10 GPU (SM121)")
        if max_len % group:
            raise typer.BadParameter(f"--max-len must be a multiple of {group}")
    if hw := available_hardware(device):
        try:
            prefill.gdn_target(hw.gpu_arch, device_type=device.type)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    # Explicit greedy (or a complete sampling policy) needs no Hub lookup.
    if temperature is None or (temperature > 0 and (top_k is None or top_p is None)):
        sampling = with_overrides(checkpoint_sampling(model, revision))
    return ChatOptions(backend, max_len, sampling, thinking, verify_tokens, draft_ids)


def assistant_message(text: str, thinking: bool) -> dict[str, str]:
    """Split a generated reply after the template's prefilled ``<think>`` or ``</think>``."""
    if thinking:
        reasoning, _, content = text.partition("</think>")
        return {"role": "assistant", "content": content, "reasoning_content": reasoning}
    return {"role": "assistant", "content": text}


class Qwen4ChatModel:
    def __init__(self, checkpoint: Path, options: ChatOptions, *, device: torch.device):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(ref.tokenizer_dir(checkpoint))
        if options.backend not in {
            "spark",
            "dflash2",
            "megakernel",
            "megakernel-spec",
            "visit",
        } and ref.is_fp8_checkpoint(json.loads((checkpoint / "config.json").read_text())):
            raise ValueError(
                "Qwen4 FP8 requires a fused megakernel, SM100/SM103 visit or GB10 spark"
            )
        weights = ref.load_qwen4_weights(checkpoint, device=device)
        self.device, config = weights.embed.device, weights.config
        if reason := vision.unsupported(checkpoint):
            print(f"Qwen4 images: off ({reason})", file=sys.stderr)
        else:
            weights = replace(weights, images=vision.Images(checkpoint, self.device))
        self.weights = weights
        # After discarding a chat replay, prefill at L needs the conv inputs back to L - lookback
        # and the GDN recurrent state at L - 1, untouched by the SYNC_EVERY discarded positions.
        spec.check_rewind(config, SYNC_EVERY)
        self.max_len, self.thinking = options.max_len, options.thinking
        cache = ref.Qwen4Cache.empty(config, self.max_len, device=self.device)
        mark_append_only(cache.kv_planes)
        if options.backend == "dflash2":
            self.backend = DFlashSpec(weights, cache, options.verify_tokens)
        elif options.backend in SPEC_BACKENDS:
            draft_options = (
                {"draft_token_ids": options.draft_token_ids}
                if options.draft_token_ids is not None
                else {}
            )
            self.backend = SPEC_BACKENDS[options.backend](
                weights,
                cache,
                mtp.load_mtp_weights(checkpoint, weights),
                options.verify_tokens,
                **draft_options,
            )
        else:
            self.backend = BACKENDS[options.backend](weights, cache)
        self.label = f"the {options.backend} backend"
        self.stops = ref.stop_tokens(self.tokenizer)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
        )

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        return self.backend.prefill(ids, start)

    def warm_prefill(self) -> torch.Tensor:
        """Warm batched kernels and short-prompt replay before the first request rebuilds
        the caches from position zero."""
        pool = current_pool.get()
        if isinstance(pool, DynamicPool):
            rows = (
                self.backend.weights.config.index_budget + 64
                if self.backend.gb10
                else prefill.CHUNK + 33
            )
            pool.ensure_all(rows)
        if self.backend.gb10:
            # Load both tile sizes in this process. The warm prompt alone is too
            # short to exercise the long FP8 tile, even after disk precompilation.
            weights = self.backend.weights
            with prefill.compile_scope(weights, prefill.SPARK_KERNELS):
                for compile_fn, op, target in self.backend.expert_kernels():
                    compile_fn(op, target)
            end = min(self.max_len, weights.config.index_budget + 64)
            # Solo-to-batch handoff refeeds one anchor. Warm its single-row projections
            # and, when capacity permits, the sparse-only indexer at a live prefix.
            if end > 1:
                self.backend.batched_prefill([0] * (end - 1), 0)
            logits = self.backend.batched_prefill([0], end - 1)
            prefill.prefill_attention.warm_spark_splits(weights.config, self.backend.cache, end)
            if isinstance(self.backend, StepPrefill):
                return self.prefill([0], 0)
            return logits
        # Warm dense, mixed and sparse-only attention, including one-token resumes. At eight
        # experts per token the short and full chunks also straddle grouped MoE's 4096-row
        # specialization (8 * rows < 32767) when capacity permits.
        cap = self.max_len
        end = min(prefill.CHUNK, cap - 1)
        batch = self.backend.batched_prefill  # Even a long batched request may end in one row.
        batch([0] * end, 0)
        batch([0], end)
        first = min(32, cap - 2)
        batch([0] * first, 0)
        batch([0], first)
        logits = batch([0] * min(prefill.CHUNK, cap - first - 1), first + 1)
        if isinstance(self.backend, StepPrefill) and self.backend.BATCH_PREFILL_MIN_TOKENS > 1:
            return self.prefill([0], 0)
        return logits

    def reply_decoder(self) -> Callable[[list[int], bool], str]:
        decoder = ReplyTextDecoder(self.tokenizer)
        # The prompt, not the generated reply, contains the opening tag.
        prefix = "<think>" if self.thinking else ""

        def decode(ids: list[int], final: bool) -> str:
            nonlocal prefix
            text = decoder.append(ids, final=final)
            if prefix and ids:
                text, prefix = prefix + text, ""
            return text

        return decode

    def assistant_message(self, ids: list[int]) -> dict[str, str]:
        return assistant_message(
            self.tokenizer.decode(ids, skip_special_tokens=False), self.thinking
        )


def load_chat_model(
    checkpoint: Path, options: ChatOptions, *, device: torch.device
) -> Qwen4ChatModel:
    return Qwen4ChatModel(checkpoint, options, device=device)


if __name__ == "__main__":
    app()
