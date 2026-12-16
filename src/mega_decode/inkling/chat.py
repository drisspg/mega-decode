"""Inkling 2 Mini in the megakernel chat (``mega_decode.megakernel.chat``).

    mega-decode --model inkling generate "Hi"

Prefill runs the PyTorch oracle (``quant.forward_tokens``: ``ref.forward_tokens``, one forward pass
into the caches, dequantizing only the routed experts of a quantized model), except on the
megakernel backends, which feed prompts of up to ``ORACLE_PREFILL`` tokens through their decode
step one token at a time, so that the caches come from the same kernels as the reply. The oracle
prefill is host-bound: about 2.1 s plus 0.9 ms per token, against 3.4 ms per decode step (GB300,
quantized experts, 2026-11-23), so it wins only past about 850 tokens. The speculative megakernel
backends can instead feed prompts through verify blocks, projecting logits only for the final
block. The default CLI profile uses parallel PyTorch prefill for suffixes of 512 tokens or more
and finishes with one verify block so a retry can recover the same logits. Backends:

- ``reference``: the oracle, one eager step at a time (a host sync per step: no CUDA graph);
- ``torch``: ``fast.decode_step`` (the oracle's dataflow on capturable kernels) in CUDA graphs;
- ``compile``: the same step under torch.compile (minutes to compile cold), in CUDA graphs;
- ``megakernel``: the step as Warpdrive megakernel launches only
  (``megakernel.InklingDecoder``: one per visit, one per core pass's messages, one for the LM
  head), in CUDA graphs, streaming the checkpoint's experts as stored (NVFP4 and MXFP8,
  ``quant.load_quantized_inkling_weights``: 19 GB of weights). It needs CuTeDSL and an
  SM100-family GPU or DGX Spark (SM121); elsewhere use ``torch``;
- ``megakernel-bf16``: the same launches on the experts' bf16 block values (49 GB), with the
  same tokens bit for bit;
- ``spec-torch``: speculative decoding with the checkpoint's DSpark drafter
  (``mega_decode.megakernel.spec.SpecStep``: draft, a ``k``-token verify through ``fast.py``'s kernels
  and acceptance on the device), in CUDA graphs; ``ChatOptions.verify_tokens`` picks the verify block ``k``
  (2 to 8, default ``SPEC_TOKENS``). Its prefill (the oracle's) also records the
  drafter's context;
- ``megakernel-spec`` (default profile): the same speculative step on megakernel launches: the verify block
  on the multi-token decoder (``megakernel.InklingDecoder.decode_block``, quantized experts as
  ``megakernel``) and the drafter's launches (``draft.DSparkMegakernel``); its prefill runs the
  verify block over the prompt by default, with the rounding of a ``k``-token forward.
  Positive temperatures use the torch Markov head and rejection sampling on the device.
  ``ChatOptions.parallel_prefill`` opts into parallel PyTorch prefill, which can change rounding.
  ``ChatOptions.verify_tokens`` picks ``k`` among 2, 4 and 8 (``spec.BLOCK_TOKENS``). On DGX Spark
  (SM121), use the default 4; 8 exceeds the per-block shared-memory limit;
  ``megakernel-spec-bf16`` takes bf16 experts.

The other backends load bf16 experts. Every backend computes the experts' numerics the
checkpoint declares (``ref.ExpertQuant``: quantized inputs, as vLLM's SM100 kernels), not HF's.

Replies are sequences of ``<|message_model|><|content_X|>...<|end_message|>`` parts, ``X`` being
``thinking`` or ``text``, closed by ``<|content_model_end_sampling|>``. The terminal hides thinking
unless ``--show-thinking`` is set. Both parts and any unmarked text remain in the turn history.
"""

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
import typer

from mega_decode.inkling import quant, ref
from mega_decode.inkling.dspark import (
    DSparkDrafter,
    load_dspark_weights,
    target_forward,
)
from mega_decode.inkling.fast import decode_step
from mega_decode.inkling.ref import (
    CONV_RING,
    InklingCache,
    forward_tokens,
    load_inkling_weights,
)
from mega_decode.inkling.spec import (
    BLOCK_TOKENS,
    DecoderTargetBlock,
    TorchTargetBlock,
)
from mega_decode.megakernel.chat import (
    SYNC_EVERY,
    ChatOptions,
    EpochLimitedBackend,
    Sampling,
    check_room,
    check_sampling,
    download,
)
from mega_decode.megakernel.constants import BLOCK
from mega_decode.megakernel.spec import SpecStep

DEFAULT_EFFORT = "low"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# A reply part: its author (a tool call's names the tool), kind (thinking, text, invoke_tool_json)
# and body, closed by <|end_message|> or still streaming.
PART = re.compile(
    r"(?:<\|message_model\|>([^<]*))?<\|content_(\w+)\|>(.*?)(<\|end_message\|>|$)", re.DOTALL
)
# Only a tool call consumes its name. Whitespace after a message marker begins ordinary prose.
TOOL_HEADER = r"<\|message_model\|>[^<\s]*"
PART_BOUNDARY = re.compile(
    rf"(?:{TOOL_HEADER}(?=<\|content_invoke_tool_))?"
    r"<\|(?:content_model_end_sampling|content_(\w+)|end_message)\|>|\Z",
    re.ASCII,
)
# Neither a possible tool name nor a partial ASCII control token is safe to print yet.
PENDING_HEADER = re.compile(rf"(?:{TOOL_HEADER})?(?:<(?:\|\w*\|?)?)?\Z", re.ASCII)


class Backend:
    """A decode backend over ``weights`` and their ``cache``, built from the checkpoint directory
    ``checkpoint`` (speculative backends read their drafter there). ``prefill`` feeds a prompt
    through the oracle unless the backend overrides it."""

    capturable = False
    quantized = False  # whether the backend takes the checkpoint's experts as stored
    max_len_multiple = 1  # the cache capacities it takes are multiples of this

    def __init__(self, weights, cache: InklingCache, checkpoint: Path):
        self.weights, self.cache = weights, cache

    @classmethod
    def from_options(cls, weights, cache: InklingCache, checkpoint: Path, options: ChatOptions):
        """The backend for the chat's ``options``."""
        return cls(weights, cache, checkpoint)

    def kernels(self) -> list[tuple]:
        """``chat.DecodeBackend.kernels``: none outside the megakernel backends."""
        return []

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed ``ids`` at positions ``start ..`` into the caches with one oracle forward pass
        (``quant.forward_tokens``); the last token's logits."""
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        return quant.forward_tokens(self.weights, tokens, start, self.cache)


class Reference(Backend):
    """One eager decode step of the oracle."""

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return forward_tokens(self.weights, token, int(pos.item()), self.cache)


class Torch(Backend):
    """``fast.decode_step``, captured by the chat's CUDA graphs."""

    capturable = True
    compiled = False  # whether the step runs under torch.compile

    def __init__(self, weights, cache: InklingCache, checkpoint: Path):
        super().__init__(weights, cache, checkpoint)
        self.fn = torch.compile(decode_step) if self.compiled else decode_step

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.fn(self.weights, token, pos, self.cache)


# Prompt tokens past which the oracle prefill beats one decode step per token: 22 / 500 / 2000
# tokens took 0.08 / 1.70 / 6.82 s through the decode step and 2.13 / 3.64 / 3.98 s through the
# oracle (GB300, quantized experts, 2026-11-23).
ORACLE_PREFILL = 850


class Megakernel(Backend):
    """``megakernel.InklingDecoder``: the step as megakernel launches, captured by the chat's
    CUDA graphs."""

    capturable = True
    quantized = True
    max_len_multiple = BLOCK  # the KV block

    def __init__(self, weights, cache: InklingCache, checkpoint: Path):
        from mega_decode.inkling.megakernel import InklingDecoder
        from mega_decode.megakernel.launch import LaunchEpochs

        super().__init__(weights, cache, checkpoint)
        self.decoder = InklingDecoder(weights)
        self.reserve_steps = LaunchEpochs(
            self.decoder.token_runners.visit.launches.values(), weights.config.num_visits
        ).reserve_steps

    def kernels(self) -> list[tuple]:
        return self.decoder.kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.decoder(token, pos, self.cache)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """Feed ``ids`` at positions ``start ..`` through the decode step, one eager step per
        token, or through the oracle when that is faster (more than ``ORACLE_PREFILL`` tokens);
        the last token's logits."""
        if len(ids) > ORACLE_PREFILL:
            return super().prefill(ids, start)
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        pos = torch.empty(1, device=tokens.device, dtype=torch.int32)
        for i in range(len(ids)):
            pos.fill_(start + i)
            logits = self.decoder(tokens[i : i + 1], pos, self.cache)
        return logits


class MegakernelBf16(Megakernel):
    """``Megakernel`` on the experts dequantized to bf16."""

    quantized = False


class Compile(Torch):
    """``Torch`` under torch.compile."""

    compiled = True


# The default verify block k. GB300 chat replies (5 prompts x low/high effort, 256 tokens), the
# geometric mean of each reply's tok/s ratio to megakernel's at context ~40 / ~1100: k=2 1.19x /
# 1.22x, k=4 1.24x / 1.36x, k=8 0.99x / 1.10x (Attention Gym, 2026-11-22).
SPEC_TOKENS = 4


class Speculative(Backend):
    """Speculative decoding (``chat.MultiTokenBackend``):
    ``mega_decode.megakernel.spec.SpecStep`` over a target block of ``tokens_per_step`` tokens and the
    checkpoint's DSpark drafter, captured by the chat's CUDA graphs. Subclasses build ``self.spec``
    (the ``SpecStep``) and a prefill that also commits the prompt's drafter features."""

    capturable = True
    verify_tokens = range(2, SYNC_EVERY + 1)  # the k it takes (a replay feeds SYNC_EVERY)

    def __init__(
        self, weights, cache: InklingCache, checkpoint: Path, tokens_per_step: int = SPEC_TOKENS
    ):
        super().__init__(weights, cache, checkpoint)
        self.tokens_per_step = tokens_per_step

    @classmethod
    def from_options(cls, weights, cache: InklingCache, checkpoint: Path, options: ChatOptions):
        return cls(weights, cache, checkpoint, verify_tokens(options))

    def drafter_max_len(self, cache: InklingCache, draft) -> int:
        """Each block's anchor sits at a position the chat keeps inside the target's caches; the
        drafter writes block_size positions from it."""
        return cache.max_len + draft.config.block_size

    def decode(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling,
    ) -> None:
        self.spec(token, pos, out, sampling)


class SpecTorch(Speculative):
    """``Speculative`` over a ``spec.TorchTargetBlock`` and the torch drafter (static:
    capturable)."""

    def __init__(
        self, weights, cache: InklingCache, checkpoint: Path, tokens_per_step: int = SPEC_TOKENS
    ):
        super().__init__(weights, cache, checkpoint, tokens_per_step)
        draft = load_dspark_weights(weights, checkpoint)
        self.visits = draft.config.target_visits
        max_len = self.drafter_max_len(cache, draft)
        self.drafter = DSparkDrafter(draft, max_len, self.tokens_per_step - 1, static=True)
        target = TorchTargetBlock(weights, cache, self.tokens_per_step, self.visits)
        self.spec = SpecStep(target, self.drafter)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        """The oracle's prefill of ``ids`` at ``start ..``, also committing their drafter
        features; the last token's logits."""
        tokens = torch.tensor(ids, device=self.weights.embed.device)
        logits, features = target_forward(
            self.weights, tokens, start, self.cache, self.visits, all_logits=False
        )
        self.drafter.commit(features, torch.arange(start, start + len(ids), device=tokens.device))
        return logits


class MegakernelSpec(Speculative):
    """``Speculative`` on megakernel launches: ``spec.DecoderTargetBlock`` (the multi-token
    decoder) and ``draft.DSparkMegakernel``."""

    quantized = True
    max_len_multiple = BLOCK  # the KV block
    verify_tokens = BLOCK_TOKENS
    parallel_prefill = False

    @classmethod
    def from_options(cls, weights, cache: InklingCache, checkpoint: Path, options: ChatOptions):
        backend = super().from_options(weights, cache, checkpoint, options)
        backend.parallel_prefill = bool(options.parallel_prefill)
        return backend

    def __init__(
        self, weights, cache: InklingCache, checkpoint: Path, tokens_per_step: int = SPEC_TOKENS
    ):
        from mega_decode.inkling.draft import DSparkMegakernel
        from mega_decode.inkling.megakernel import (
            FEATURE_VISITS,
            InklingDecoder,
        )
        from mega_decode.megakernel.launch import LaunchEpochs

        super().__init__(weights, cache, checkpoint, tokens_per_step)
        draft = load_dspark_weights(weights, checkpoint)
        if draft.config.target_visits != (*FEATURE_VISITS, weights.config.num_visits):
            raise ValueError(
                f"the decoder exports features of {FEATURE_VISITS} and the final state"
            )
        k = self.tokens_per_step
        decoder = InklingDecoder(weights, block_tokens=k)
        self.target = DecoderTargetBlock(decoder, cache)
        self.drafter = DSparkMegakernel(draft, self.drafter_max_len(cache, draft), k - 1)
        self.spec = SpecStep(self.target, self.drafter, compile_accept=True)
        self.reserve_steps = LaunchEpochs(
            [
                *decoder.block_runners.visit.launches.values(),
                self.drafter.backbone,
                self.drafter.head,
                self.drafter.ctx,
            ],
            weights.config.num_visits,
        ).reserve_steps

    def kernels(self) -> list[tuple]:
        calls = self.target.decoder.kernels(block=True) + self.drafter.kernels()
        if self.parallel_prefill:
            from mega_decode.inkling.prefill import MIN_PREFILL, prefill_kernels

            if self.cache.max_len >= MIN_PREFILL:
                calls += prefill_kernels(self.weights.embed.device)
        return calls

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        if not self.parallel_prefill:
            return self.prefill_blocks(ids, start)
        from mega_decode.inkling.prefill import prefill_prompt

        return prefill_prompt(self, ids, start)

    def prefill_blocks(self, ids: list[int], start: int) -> torch.Tensor:
        """Prefill causal verify blocks and return the last real row's logits.

        Pad the final block as for rejected drafts: decode overwrites the padding before
        use. Only this block needs logits; the earlier blocks just fill the two caches.
        """
        k = self.tokens_per_step
        padding = -len(ids) % k
        tokens = torch.tensor(ids + [ids[-1]] * padding, device=self.weights.embed.device)
        positions = torch.arange(start, start + tokens.numel(), device=tokens.device)
        last = tokens.numel() - k
        for first in range(0, last, k):
            block = positions[first : first + k]
            self.drafter.commit(self.target.features(tokens[first : first + k], block[:1]), block)
        block = positions[last:]
        logits, features = self.target(tokens[last:], block[:1])
        last_row = k - padding - 1
        row = torch.arange(last_row, last_row + 1, device=tokens.device) if padding else None
        self.drafter.commit(features, block, last=row)
        return logits[last_row]


class MegakernelSpecBf16(MegakernelSpec):
    """``MegakernelSpec`` on the experts dequantized to bf16."""

    quantized = False


BACKENDS = {
    "reference": Reference,
    "torch": Torch,
    "compile": Compile,
    "megakernel": Megakernel,
    "megakernel-bf16": MegakernelBf16,
    "spec-torch": SpecTorch,
    "megakernel-spec": MegakernelSpec,
    "megakernel-spec-bf16": MegakernelSpecBf16,
}


def reply_parts(text: str, *, final: bool = True) -> list[tuple[str, str, bool]]:
    """Terminal/history parts as (kind, body, closed). Outside a tagged part, text is an answer."""
    if not final:
        text = PENDING_HEADER.sub("", text)
    parts = []
    start, kind = 0, None
    for boundary in PART_BOUNDARY.finditer(text):
        body = text[start : boundary.start()].replace("<|message_model|>", "")
        if kind in ("text", "thinking") or (kind is None and body):
            parts.append((kind or "text", body, bool(boundary[0])))
        start, kind = boundary.end(), boundary[1]
    return parts


def assistant_message(text: str) -> dict:
    """The chat-template message of a reply decoded with its special tokens. The template keeps
    one thinking and one text part per message, so a reply with several parts of a kind
    re-renders them joined (and thinking first). Unmarked text re-renders as a tagged text part.
    The next turn reuses the cache when the rendered tokens match, and rebuilds it otherwise."""
    parts = reply_parts(text)
    message = {"role": "assistant", "content": "".join(t for k, t, _ in parts if k == "text")}
    thinking = "".join(t for k, t, _ in parts if k == "thinking")
    if thinking:
        message["reasoning_content"] = thinking
    return message


# A LoRA tensor of the language model's attention projections in a PEFT adapter.
LORA_A = re.compile(
    r"language_model\.layers\.(\d+)\.self_attn\.([qkvo])_proj\.linear\.lora_A\.weight$"
)


def adapter_dir(adapter: str, tqdm_class: type | None = None) -> Path:
    path = Path(adapter)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            adapter,
            revision=ref.REVISIONS.get(adapter),
            allow_patterns=["adapter_*"],
            tqdm_class=tqdm_class,
        )
    )


@torch.no_grad()
def merge_lora(weights, adapter: str | Path):
    """Merge a PEFT LoRA adapter of the attention projections (q, k, v, o: the checkpoint's
    ``wq``, ``wk``, ``wv``, ``wo``, as transformers names them) into ``weights`` in place, in
    fp32 and rounded to the weights' bf16. ``adapter`` is a Hub repo or a directory; an adapter
    with other target modules, rsLoRA, DoRA or a rank pattern is rejected."""
    from safetensors import safe_open

    path = download(str(adapter), adapter_dir)
    config = json.loads((path / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern"):
        raise ValueError(f"{adapter}: only plain LoRA adapters merge")
    scale = config["lora_alpha"] / config["r"]
    merged = 0
    with safe_open(
        str(path / "adapter_model.safetensors"), "pt", device=str(weights.embed.device)
    ) as f:
        for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
            if not (match := LORA_A.search(name)):
                if "lora_B" not in name:
                    raise ValueError(f"{adapter}: {name} adapts a module the megakernel lacks")
                continue
            a = f.get_tensor(name).float()
            b = f.get_tensor(name.replace("lora_A", "lora_B")).float()
            weight = getattr(weights.layers[int(match[1])], f"w{match[2]}")
            weight.copy_(weight.float().addmm_(b, a, alpha=scale))
            merged += 1
    if merged != 4 * len(weights.layers):
        raise ValueError(f"{adapter}: merged {merged} projections, expected q, k, v, o per layer")


class InklingChatModel:
    def __init__(self, checkpoint: Path, options: ChatOptions, *, device: torch.device):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        backend = BACKENDS[options.backend]
        load = quant.load_quantized_inkling_weights if backend.quantized else load_inkling_weights
        self.weights = load(checkpoint, device=device)
        self.device = self.weights.embed.device
        if options.adapter is not None:
            merge_lora(self.weights, options.adapter)
        if options.loops is not None:
            check_loops(options)
            self.weights = replace(
                self.weights, config=replace(self.weights.config, num_passes=options.loops)
            )
        # The chat feeds up to SYNC_EVERY positions past a stop token (a speculative step's
        # rejected ones included), then resumes at the stop token's position: its convolutions
        # read the kernel - 1 earlier ring rows, which that over-run must not have overwritten.
        if SYNC_EVERY + self.weights.config.conv_kernel - 1 > CONV_RING:
            raise ValueError(f"CONV_RING {CONV_RING} is too short for SYNC_EVERY {SYNC_EVERY}")
        self.max_len = options.max_len
        self.cache = InklingCache.empty(self.weights.config, options.max_len, device=self.device)
        self.backend = backend.from_options(self.weights, self.cache, checkpoint, options)
        self.label = f"the {options.backend} backend"
        self.effort = reasoning_effort(options)
        self.show_thinking = options.show_thinking
        self.stops = ref.stop_tokens(self.tokenizer)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return ref.chat_prompt_ids(self.tokenizer, messages, self.effort)

    def warm_prefill(self) -> torch.Tensor | None:
        """Load parallel prefill's cached Warpdrive kernels and warm cuBLAS before the first long
        prompt; prefill and verify-block kernels are precompiled with decode."""
        if not (isinstance(self.backend, MegakernelSpec) and self.backend.parallel_prefill):
            return None
        from mega_decode.inkling.prefill import MIN_PREFILL, warm_prefill

        if self.max_len < MIN_PREFILL:
            return None
        return warm_prefill(self.backend)

    def prefill(self, ids: list[int], start: int) -> torch.Tensor:
        if isinstance(self.backend, EpochLimitedBackend):
            # At most one verify/target step or drafter context launch per prompt token.
            self.backend.reserve_steps(len(ids))
        return self.backend.prefill(ids, start)

    def reply_text(self, ids: list[int], *, final: bool = True) -> str:
        """Render the terminal reply without changing the assistant message kept in history."""
        decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        shown = []
        for kind, text, closed in reply_parts(decoded, final=final):
            if kind == "text":
                shown.append(text)
            elif self.show_thinking:
                shown.append(f"[thinking]{text}" + ("[/thinking]\n" if closed else ""))
        return "".join(shown)

    def reply_decoder(self) -> Callable[[list[int], bool], str]:
        ids: list[int] = []
        shown = 0

        def decode(new: list[int], final: bool) -> str:
            nonlocal shown
            ids.extend(new)
            text = self.reply_text(ids, final=final)
            if not final:
                text = text.rstrip("\ufffd")  # an incomplete multibyte token sequence can change
            delta, shown = text[shown:], len(text)
            return delta

        return decode

    def assistant_message(self, ids: list[int]) -> dict:
        return assistant_message(self.tokenizer.decode(ids, skip_special_tokens=False))


def checkpoint_dir(path_or_repo: str | Path, tqdm_class=None, *, options: ChatOptions) -> Path:
    """``ref.checkpoint_dir`` of the files the backend reads: the speculative ones' drafter
    (``mtp.safetensors``) comes from the target's snapshot."""
    drafter = issubclass(BACKENDS[options.backend], Speculative)
    return ref.checkpoint_dir(path_or_repo, tqdm_class, drafter=drafter)


def check_options(options: ChatOptions):
    check_sampling(options.sampling)
    check_room(options.max_len)
    if options.backend not in BACKENDS:
        raise typer.BadParameter(f"Inkling backends: {sorted(BACKENDS)}, got {options.backend!r}")
    check_loops(options)
    backend = BACKENDS[options.backend]
    if options.parallel_prefill and backend is not MegakernelSpec:
        raise typer.BadParameter("--parallel-prefill requires --backend megakernel-spec")
    if issubclass(backend, Speculative):
        verify_tokens(options)
    elif options.verify_tokens is not None:
        raise typer.BadParameter("--verify-tokens applies to the speculative backends")
    if options.max_len % backend.max_len_multiple:
        raise typer.BadParameter(
            f"--max-len must be a multiple of {backend.max_len_multiple} on {options.backend}"
        )
    reasoning_effort(options)


def check_loops(options: ChatOptions):
    if options.loops is not None:
        if options.loops < 1:
            raise typer.BadParameter("--loops must be positive")
        if issubclass(BACKENDS[options.backend], Speculative):
            raise typer.BadParameter(
                "--loops requires a target-only backend: DSpark uses fixed feature visits"
            )


def verify_tokens(options: ChatOptions) -> int:
    """A speculative backend's verify block ``k``: ``--verify-tokens`` (``SPEC_TOKENS`` when not
    given), one of the backend's ``verify_tokens``."""
    k = SPEC_TOKENS if options.verify_tokens is None else options.verify_tokens
    allowed = BACKENDS[options.backend].verify_tokens
    if k not in allowed:
        raise typer.BadParameter(f"--verify-tokens on {options.backend}: one of {list(allowed)}")
    return k


def reasoning_effort(options: ChatOptions) -> str | float:
    """The chat template's ``reasoning_effort``: a level name or a number in [0, 0.99]
    (``DEFAULT_EFFORT`` when not given)."""
    try:
        return parse_effort(
            DEFAULT_EFFORT if options.reasoning_effort is None else options.reasoning_effort
        )
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--reasoning-effort") from error


def parse_effort(effort: str | float) -> str | float:
    """Normalize a CLI or HTTP effort for the template, which expects numbers as numbers."""
    if effort in EFFORTS:
        return effort
    try:
        value = float(effort)
    except (TypeError, ValueError):
        pass
    else:
        if not isinstance(effort, bool) and 0 <= value <= 0.99:
            return value
    raise ValueError(f"reasoning effort must be one of {EFFORTS} or 0-0.99")


def load_chat_model(
    checkpoint: Path, options: ChatOptions, *, device: torch.device
) -> InklingChatModel:
    return InklingChatModel(checkpoint, options, device=device)
