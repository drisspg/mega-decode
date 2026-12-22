"""Command-line choices, defaults and the rules between options, importable without PyTorch."""

from pathlib import Path
from typing import Literal

import typer

Model = Literal["inkling", "qwen4", "glimmer"]
Backend = Literal["megakernel", "megakernel-spec", "dflash2", "spark"]
Precision = Literal["fp8", "bf16", "nvfp4"]
KVCache = Literal["auto", "bf16", "nvfp4"]
# The keys of qwen4.chat.BACKENDS, for its developer CLI.
Qwen4Backend = Literal[
    "spec-torch",
    "megakernel-spec",
    "dflash2",
    "reference",
    "torch",
    "spark",
    "megakernel",
    "staged",
    "visit",
]

INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
QWEN4_MODEL = "Qwen/Qwen4-35B-A3B"
QWEN4_BACKEND = "megakernel-spec"
# What the developer CLI loads.
SUPPORTED_MODELS = "Qwen/Qwen4-35B-A3B as a Hub repo or a local checkpoint directory"


def check_model_options(
    model: Model,
    checkpoint: Path | None,
    backend: Backend | None,
    draft_vocab: Path | None,
    *,
    precision: Precision | None,
    thinking: bool | None,
    loops: int | None,
    parallel_prefill: bool | None,
    adapter: str | None,
    reasoning_effort: str | None,
    show_thinking: bool,
    kv_cache: KVCache,
) -> None:
    """Reject options that ``model`` or its checkpoint lacks on any GPU."""
    if checkpoint is not None and not (checkpoint / "config.json").is_file():
        raise typer.BadParameter(f"Missing config.json in {checkpoint}", param_hint="--checkpoint")
    if kv_cache == "nvfp4" and model != "glimmer":
        raise typer.BadParameter("--kv-cache nvfp4 applies only to --model glimmer")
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
    else:
        for name, value in (("--draft-vocab", draft_vocab), ("--thinking", thinking)):
            if value is not None:
                raise typer.BadParameter(f"{name} applies only to --model qwen4")
        if backend in ("spark", "dflash2"):
            raise typer.BadParameter(f"--backend {backend} applies only to --model qwen4")
    if precision is not None:
        # It picks one of the model's Hub checkpoints; a local one declares its own.
        if model == "inkling":
            raise typer.BadParameter("--precision applies only to --model qwen4 or glimmer")
        if checkpoint is not None:
            raise typer.BadParameter(
                "--precision selects a Hub checkpoint; omit it with --checkpoint"
            )
        choices = ("fp8", "bf16") if model == "qwen4" else ("bf16", "nvfp4")
        if precision not in choices:
            raise typer.BadParameter(f"--model {model} accepts --precision {' or '.join(choices)}")
    if kv_cache == "nvfp4" and checkpoint is None and precision != "nvfp4":
        raise typer.BadParameter(
            "--kv-cache nvfp4 needs --precision nvfp4 or a --checkpoint trained for it"
        )


def check_sessions(batch_size: int | None, sessions: int | None, paged: bool | None) -> None:
    if batch_size is not None and sessions not in (None, 1):
        raise typer.BadParameter("--batch-size cannot use multiple --sessions")
    if paged and sessions == 1 and batch_size is None:
        raise typer.BadParameter("--paged-kv needs multiple sessions; use --sessions 2 or more")
