"""Qwen4-35B-A3B text chat. Prefill runs the eager oracle (the megakernel backend feeds short
prompts through its decode step instead); decode backends:

- ``megakernel`` (SM100 only): cooperative layer fusion over the oracle's
  position-indexed caches in CUDA graphs. ``visit`` forces one cooperative launch per layer;
  ``staged`` runs the same model with stream-ordered stage kernels. Their GEMV reductions
  can produce different greedy tokens from torch on close logits;
- ``torch``: ``fast.decode_step``, captured by the chat's CUDA graphs. Its grouped expert
  GEMMs are capturable on SM90-SM110 only (elsewhere ``grouped_mm`` syncs);
- ``spec-torch``: greedy speculative decoding with the checkpoint's MTP head, a captured torch
  verify block (``--verify-tokens``) and device-side acceptance.
  Like ``torch`` it requires SM90–SM110. Near ties may round differently than in one-token decode;
- ``megakernel-spec`` (default): greedy block verification on SM100, one MTP draft/verify/accept step
  per graph replay. ``--draft-vocab`` optionally restricts MTP to a JSON array of token IDs;
  verification always uses the full vocabulary. Like ``spec-torch``, its greedy decisions
  are in block-forward rounding;
- ``reference``: eager oracle steps (a host sync per step).

    python -m mega_decode.qwen4.chat --backend reference --prompt Hi
"""

import json
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated

import torch
import typer

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.chat import SYNC_EVERY, ChatOptions
from mega_decode.megakernel.spec import SpecStep, prefill_blocks
from mega_decode.qwen4 import fast, geometry, mtp, ref, spec
from mega_decode.qwen4.ref import CHECKPOINT_REVISION
from mega_decode.qwen4.serve import MODEL, ReplyTextDecoder

# Bound both the number of new queries and the oracle's fp32 attention score matrix
# (query heads, new queries, cached + new keys), including on a long conversation's cache miss.
PREFILL_CHUNK = 2048
PREFILL_SCORE_BYTES = 2 << 30


class Reference:
    capturable = False

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        self.weights, self.cache = weights, cache

    def kernels(self) -> list[tuple]:
        return []

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return ref.forward_tokens(self.weights, token, int(pos.item()), self.cache)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        group = self.weights.config.index_group
        bytes_per_score = self.weights.config.num_q_heads * torch.float32.itemsize
        while tokens.numel():
            cap = min(PREFILL_CHUNK, tokens.numel())
            # start + cap is an upper bound on the actual span, even after shrinking the chunk.
            queries = PREFILL_SCORE_BYTES // (bytes_per_score * (start + cap))
            count = min(cap, max(group, queries // group * group))
            logits = self.prefill_chunk(tokens[:count], start)
            tokens = tokens[count:]
            start += count
        return logits

    def prefill_chunk(self, tokens: torch.Tensor, start: int) -> torch.Tensor:
        return ref.forward_tokens(self.weights, tokens, start, self.cache)


def check_grouped_mm(device: torch.device) -> None:
    if not (
        device.type == "cuda"
        and torch.cuda.is_available()
        and 9 <= torch.cuda.get_device_capability(device)[0] <= 11
    ):
        raise ValueError("the torch backend's grouped_mm is capturable on SM90-SM110 only")


class Torch(Reference):
    capturable = True

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache):
        check_grouped_mm(weights.embed.device)
        super().__init__(weights, cache)

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return fast.decode_step(self.weights, token, pos, self.cache)


class SpecBackend:
    """Verify-block width and MTP context prefill shared by the speculative backends."""

    default_verify_tokens: int
    prefill_context: mtp.MTPDrafter

    @classmethod
    def verify_tokens(cls, value: int | None) -> int:
        width = cls.default_verify_tokens if value is None else value
        geometry.check_verify_tokens(width)
        return width

    def prefill_chunk(self, tokens: torch.Tensor, start: int) -> torch.Tensor:
        positions = torch.arange(start, start + tokens.numel(), device=tokens.device)
        return ref.forward_tokens(
            self.weights,
            tokens,
            start,
            self.cache,
            observe=partial(self.prefill_context.commit, positions=positions),
        )


class SpecTorch(SpecBackend, Torch):
    """Greedy block decoding. Prefill (including rewound turns) restores both models' caches."""

    default_verify_tokens = geometry.MAX_VERIFY_TOKENS

    def __init__(
        self,
        weights: ref.Qwen4Weights,
        cache: ref.Qwen4Cache,
        draft_weights: mtp.MTPWeights,
        tokens_per_step: int | None = None,
    ):
        super().__init__(weights, cache)
        self.tokens_per_step = self.verify_tokens(tokens_per_step)
        target = fast.TorchTargetBlock(weights, cache, self.tokens_per_step)
        self.drafter = mtp.MTPDrafter(
            draft_weights, cache.tokens, self.tokens_per_step - 1, kernels=fast.FAST
        )
        self.prefill_context = self.drafter
        self.decode = SpecStep(target, self.drafter)


# Keep the oracle for long prompts. On the staged backend, 32 / 256 / 1024 tokens took
# 0.18 / 1.47 / 5.87 s by step replay and 0.76 / 1.29 / 1.91 s by oracle (GB200, 2026-12-04).
ORACLE_PREFILL = 200


class Megakernel(Reference):
    capturable = True

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, *, layer_mode=None):
        # Imported here so that the torch and reference backends never load CuTeDSL.
        from mega_decode.qwen4.runner import Qwen4Megakernel

        super().__init__(weights, cache)
        self.runner = Qwen4Megakernel(weights, cache, layer_mode=layer_mode)
        if self.runner.epochs is not None:
            self.reserve_steps = self.runner.epochs.reserve_steps
        device = weights.embed.device
        self.token = torch.zeros(1, device=device, dtype=torch.long)
        self.pos = torch.zeros(1, device=device, dtype=torch.int32)
        self.prefill_step: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None

    def kernels(self) -> list[tuple]:
        return self.runner.kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.runner.step(token, pos)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed up to ``ORACLE_PREFILL`` tokens through the decode step, one CUDA-graph replay
        per token, so that their caches come from the same kernels as the reply; longer prompts
        go through the oracle."""
        if len(ids) > ORACLE_PREFILL:
            return super().prefill(ids, start)
        if self.prefill_step is None and self.runner.epochs is not None:
            # Lazy capture adds a warm-up and a capture beyond Chat.prefill's reservation.
            # Reserve the whole batch: a reset here would retire that earlier reservation.
            self.reserve_steps(len(ids) + 2)
        tokens = torch.tensor(ids, device=self.token.device)
        for i in range(len(ids)):
            self.token.copy_(tokens[i : i + 1])
            self.pos.fill_(start + i)
            if self.prefill_step is None:
                self.capture()  # replay idempotently rewrites the first token fed by warm-up
            self.prefill_step.replay()
        return self.logits.clone()  # the chat's decode graph overwrites the runner's logits

    def capture(self):
        """Capture one step on ``self.token`` and ``self.pos`` after an eager warm-up step,
        which feeds the current token at the current position."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.runner.step(self.token, self.pos)
        torch.cuda.current_stream().wait_stream(stream)
        self.prefill_step = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prefill_step):
            self.logits = self.runner.step(self.token, self.pos)


class MegakernelSpec(SpecBackend, Reference):
    """Capture draft, block verify and device acceptance together; stream after every step."""

    capturable = True
    max_replay_steps = 1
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

        super().__init__(weights, cache)
        self.tokens_per_step = self.verify_tokens(tokens_per_step)
        self.target = BlockTarget(weights, cache, self.tokens_per_step)
        self.drafter = MTPMegakernel(
            draft_weights, cache.tokens, self.tokens_per_step - 1, draft_token_ids=draft_token_ids
        )
        self.prefill_context = self.drafter.context
        self.decode = SpecStep(self.target, self.drafter, compile_accept=True)
        self.reserve_steps = LaunchEpochs(
            (self.drafter.attention.launch, self.drafter.mlp.launch),
            self.drafter.num_drafts,
            generations=self.target.generations,
            scratch=self.target.epoch_scratch(),
        ).reserve_steps

    def kernels(self) -> list[tuple]:
        return list(dict.fromkeys(self.target.kernels() + self.drafter.kernels()))

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        if len(ids) > PREFILL_CHUNK:
            return super().prefill(ids, start)
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        return prefill_blocks(
            self.target, self.drafter, tokens, start, features_only=self.target.features_only
        )


SPEC_BACKENDS = {"spec-torch": SpecTorch, "megakernel-spec": MegakernelSpec}
BACKENDS = {
    **SPEC_BACKENDS,
    "reference": Reference,
    "torch": Torch,
    "megakernel": Megakernel,
    "staged": partial(Megakernel, layer_mode="staged"),
    "visit": partial(Megakernel, layer_mode="visit"),
}
DEFAULT_BACKEND = "megakernel-spec"
checkpoint_dir = ref.checkpoint_dir


def read_draft_vocab(path: Path, model: str, revision: str) -> tuple[int, ...]:
    try:
        ids = json.loads(path.read_text())
        if not isinstance(ids, list):
            raise typer.BadParameter(
                "expected a JSON array of token IDs", param_hint="--draft-vocab"
            )
        vocab_size = ref.Qwen4Config.vocab_size
        if (model, revision) != (MODEL, CHECKPOINT_REVISION) or Path(model).exists():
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


def check_options(
    model: str,
    backend: str,
    max_len: int,
    temperature: float,
    thinking: bool,
    verify_tokens: int | None,
    draft_vocab: Path | None,
    *,
    revision: str = CHECKPOINT_REVISION,
) -> ChatOptions:
    """Validate the CLI inputs before downloading or loading the checkpoint weights."""
    driver.check_temperature(temperature)
    driver.check_room(max_len)
    if backend not in BACKENDS:
        raise typer.BadParameter(f"Qwen4 backends: {sorted(BACKENDS)}, got {backend!r}")
    draft_ids = None
    if draft_vocab is not None:
        if backend != "megakernel-spec":
            raise typer.BadParameter("--draft-vocab applies only to megakernel-spec")
        draft_ids = read_draft_vocab(draft_vocab, model, revision)
    if backend in SPEC_BACKENDS:
        if temperature != 0:
            raise typer.BadParameter(f"{backend} decodes greedily only (--temperature 0)")
        try:
            SPEC_BACKENDS[backend].verify_tokens(verify_tokens)
            if backend == "spec-torch":
                check_grouped_mm(torch.device("cuda"))
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    elif verify_tokens is not None:
        raise typer.BadParameter("--verify-tokens applies to speculative backends only")
    group = ref.Qwen4Config.index_group
    if backend in {"megakernel", "megakernel-spec", "visit", "staged"}:
        try:
            geometry.check_capacity(max_len, group)
            geometry.check_device(torch.device("cuda"))
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
    elif max_len % group:
        raise typer.BadParameter(f"--max-len must be a multiple of {group}")
    return ChatOptions(backend, max_len, temperature, thinking, verify_tokens, draft_ids)


def assistant_message(text: str, thinking: bool) -> dict[str, str]:
    """Split a generated reply after the template's prefilled ``<think>`` or ``</think>``."""
    if thinking:
        reasoning, _, content = text.partition("</think>")
        return {"role": "assistant", "content": content, "reasoning_content": reasoning}
    return {"role": "assistant", "content": text}


class Qwen4ChatModel:
    def __init__(self, checkpoint: Path, options: ChatOptions):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(ref.tokenizer_dir(checkpoint))
        weights = ref.load_qwen4_weights(checkpoint)
        config = weights.config
        # After discarding a chat replay, prefill at L needs the conv inputs back to L - lookback
        # and the GDN recurrent state at L - 1, untouched by the SYNC_EVERY discarded positions.
        spec.check_rewind(config, SYNC_EVERY)
        self.max_len, self.thinking = options.max_len, options.thinking
        cache = ref.Qwen4Cache.empty(config, self.max_len)
        if options.backend in SPEC_BACKENDS:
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


def load_chat_model(checkpoint: Path, options: ChatOptions) -> Qwen4ChatModel:
    return Qwen4ChatModel(checkpoint, options)


app = typer.Typer(add_completion=False, help="Qwen4 developer CLI; all decode backends.")


@app.command()
def main(
    model: str = typer.Option(MODEL, help=f"the model: {driver.SUPPORTED_MODELS}"),
    revision: str = typer.Option(CHECKPOINT_REVISION, help="Hub revision for config and weights"),
    backend: str = typer.Option(DEFAULT_BACKEND, help=f"decode backend: {', '.join(BACKENDS)}"),
    max_len: int = typer.Option(4096, help="cache capacity (tokens)"),
    max_new_tokens: int | None = typer.Option(
        None, help="cap on tokens per reply; default: until a stop token or full caches"
    ),
    temperature: float = typer.Option(0.0, help="0: greedy"),
    thinking: bool = typer.Option(False, help="Qwen4 thinking mode"),
    verify_tokens: int | None = typer.Option(None, help="verify block size (anchor + drafts)"),
    draft_vocab: Annotated[Path | None, typer.Option(help="MTP draft IDs as a JSON array")] = None,
    prompt: str | None = typer.Option(None, help="answer one prompt and exit"),
):
    driver.quiet_libraries()
    options = check_options(
        model,
        backend,
        max_len,
        temperature,
        thinking,
        verify_tokens,
        draft_vocab,
        revision=revision,
    )
    family = driver.family_module(model, revision=revision)
    chat = driver.load_chat(family, model, options, revision=revision)
    if prompt is not None:
        driver.run_turn(chat, prompt, max_new_tokens, temperature)
        return
    driver.console.print(
        f"[bold]{model}[/] on {chat.model.label}, {max_len} tokens. Empty line or Ctrl-D to quit."
    )
    while True:
        try:
            text = driver.console.input("[bold cyan]you>[/] ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            break
        try:
            driver.run_turn(chat, text, max_new_tokens, temperature)
        except driver.CacheFull:
            driver.console.print(
                f"[yellow]The conversation filled max_len = {max_len}: starting over.[/]"
            )
            chat.restart()
            try:
                driver.run_turn(chat, text, max_new_tokens, temperature)
            except driver.CacheFull as error:
                driver.console.print(f"[red]{error}[/]")


if __name__ == "__main__":
    app()
