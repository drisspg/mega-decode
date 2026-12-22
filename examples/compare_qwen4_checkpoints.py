"""Compare next-token distributions on both recorded continuations of each Qwen4 prompt.

Record each checkpoint in its own process and new directory. On CPU, compare the dumps in
reference, candidate order: ``compare BF16_DIR FP8_DIR result.json`` computes KL(BF16||FP8)
in nats over the full vocabulary. Each recorded prediction gets equal weight, so contexts
shared by two continuations are counted in both. Scores include the prefill seed and the
final replay's clipped commits, but exclude the interior of the prompt.
Run as ``python examples/compare_qwen4_checkpoints.py``. When using ``python -P`` with an
isolated runtime, also put this script's ``examples/`` directory on PYTHONPATH for its helpers.
"""

import hashlib
import inspect
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import Command, Group, check_arguments

app = typer.Typer(cls=Group, rich_markup_mode=None)


@app.command(cls=Command)
def record(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output: Path,
    hf: Annotated[bool, typer.Option(help="Use the native HF FP8 model.")] = False,
    block: Annotated[bool, typer.Option(help="Use the production T3 target verify path.")] = False,
) -> None:
    """Write one lossless full-vocabulary logit tensor per continuation, one checkpoint resident."""
    if hf and block:
        raise typer.BadParameter("--hf and --block select different backends")
    config_file = checkpoint / "config.json"
    config = ref.Qwen4Config.from_hf(json.loads(config_file.read_text()))
    device = current_device()
    meta = provenance(
        {"recorder": Path(__file__), "fixture": FIXTURE, "config": config_file},
        {"checkpoint": str(checkpoint.resolve())},
        device=device,
    )
    output.mkdir(parents=True, exist_ok=False)
    if hf:
        import transformers

        model = load_hf_fp8(checkpoint, device)
        fp8 = True  # load_hf_fp8 verifies the native expert and embedding storage.
        score = partial(hf_logits, model)
        name = "hf_fp8_prompt_prefill_cached_single_token_decode"
        # An extracted transformers source tree may have an unrelated enclosing Git checkout.
        source = Path(inspect.getfile(type(model))).resolve()
        meta["hf_model"] = {
            "transformers_version": transformers.__version__,
            "validated_with": "transformers@cff9901b",
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    else:
        geometry.check_device(device)
        weights = ref.load_qwen4_weights(checkpoint, device=device)
        fp8 = weights.fp8
        cache = ref.Qwen4Cache.empty(
            weights.config, PretokenizedModel.max_len, device=weights.embed.device
        )
        if block:
            backend = chat.MegakernelSpec(
                weights, cache, mtp.load_mtp_weights(checkpoint, weights)
            )
            score = partial(block_logits, backend)
            name = "megakernel_spec_teacher_forced_block"
        else:
            backend = chat.Megakernel(weights, cache)
            score = partial(plain_logits, backend)
            name = "megakernel"
        driver.compile_kernels(backend.kernels())
    meta.update(
        backend=name,
        precision="fp8" if fp8 else "bf16",
        vocab_size=config.vocab_size,
    )
    for name, prompt, targets in trajectories():
        ids = prompt + targets
        if not prompt or min(ids) < 0 or max(ids) >= config.vocab_size:
            raise ValueError(f"{name}: token IDs outside the model vocabulary or empty prompt")
        if len(prompt) + len(targets) - 1 > PretokenizedModel.max_len:
            raise ValueError(f"{name}: teacher-forced prefix exceeds the decode cache")
        logits = score(prompt, targets).cpu().contiguous()
        if logits.shape != (len(targets), config.vocab_size) or not logits.isfinite().all():
            raise ValueError(f"{name}: invalid or nonfinite logits")
        if (
            not fp8
            and not block
            and name.endswith("/plain")
            and logits.argmax(-1).tolist() != targets
        ):
            raise ValueError(f"{name}: BF16 plain logits did not reproduce the fixture")
        path = output / f"{name}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({name: logits}, path)
        print(f"{name}: recorded {len(targets)} rows", flush=True)
    # A partial recording must never look complete to the comparator.
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


@app.command(cls=Command)
def compare(reference: Path, candidate: Path, json_out: Path) -> None:
    """Compare all eight trajectories on CPU. Argument order sets the direction of KL."""
    fixture_hash = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    a, b = (json.loads((d / "manifest.json").read_text()) for d in (reference, candidate))
    if any(m["fixture"]["source_sha256"] != fixture_hash for m in (a, b)):
        raise ValueError(f"both dumps must have been made with the current {FIXTURE.name}")
    if a["vocab_size"] != b["vocab_size"]:
        raise ValueError("the two vocabularies have different sizes")
    cases = {}
    total_matches, all_kl = 0, []
    for name, _, targets in trajectories():
        x, y = (load_file(d / f"{name}.safetensors")[name] for d in (reference, candidate))
        if x.shape != y.shape or x.shape != (len(targets), a["vocab_size"]):
            raise ValueError(f"{name}: expected one full-vocabulary row per target")
        matches, kl = distribution_metrics(x, y)
        cases[name] = summary(matches, kl)
        total_matches += matches
        all_kl.extend(kl)
    aggregate = summary(total_matches, all_kl)
    output = {"reference": a, "candidate": b, "trajectories": cases, "aggregate": aggregate}
    json_out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    check_arguments(app)  # --help and mistyped options exit here, before the slow imports

import torch
from bench_qwen4_decode import FIXTURE, PretokenizedModel, load_fixture
from safetensors.torch import load_file, save_file
from validate_qwen4_fp8 import load_hf_fp8

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import chat, geometry, mtp, ref


def trajectories() -> Iterator[tuple[str, list[int], list[int]]]:
    for name, case in load_fixture()["cases"].items():
        for label in ("plain", "spec"):
            trace = case[label]
            targets = [trace["prefill_seed"], *trace["committed_ids"]]
            yield f"{name}/{label}", case["prompt_ids"], targets


def plain_logits(backend: chat.Megakernel, prompt: list[int], targets: list[int]) -> torch.Tensor:
    """Score with production prefill and the single-token megakernel, never sampling a token."""
    seed = backend.prefill(prompt, 0)
    scores = seed.new_empty((len(targets), seed.numel()))
    scores[0].copy_(seed)
    token = seed.new_empty(1, dtype=torch.long)
    pos = seed.new_empty(1, dtype=torch.int32)
    backend.reserve_steps(len(targets) - 1)
    for i, teacher in enumerate(targets[:-1], 1):
        # step reuses its output buffer; copy before feeding the next known token.
        scores[i].copy_(backend.step(token.fill_(teacher), pos.fill_(len(prompt) + i - 1)))
    return scores


def block_logits(
    backend: chat.MegakernelSpec, prompt: list[int], targets: list[int]
) -> torch.Tensor:
    """Score the same teachers with production block rounding, not speculative proposals."""
    width = backend.tokens_per_step
    teachers = targets[:-1]
    padding = -len(teachers) % width
    if len(prompt) + len(teachers) + padding > backend.cache.max_len:
        raise ValueError("teacher-forced block padding exceeds the decode cache")
    seed = backend.prefill(prompt, 0)
    scores = seed.new_empty((len(targets), seed.numel()))
    scores[0].copy_(seed)
    if teachers:
        tokens = backend.prompt_tokens.new_tensor(teachers + [teachers[-1]] * padding)
        blocks = tokens.view(-1, width)
        backend.reserve_steps(len(blocks))
        for i, block in enumerate(blocks.unbind()):
            start = i * width
            pos = backend.prompt_pos.fill_(len(prompt) + start)
            logits, features = backend.target(block, pos)
            backend.drafter.commit(features, (pos + backend.target.offsets).long())
            # The final padded rows are causally invisible to all scored rows.
            rows = min(width, len(teachers) - start)
            scores[1 + start : 1 + start + rows].copy_(logits[:rows])
    return scores


def hf_logits(model: torch.nn.Module, prompt: list[int], targets: list[int]) -> torch.Tensor:
    """Prefill the native HF FP8 model, then feed each known ID into the live decode cache."""
    ids = torch.tensor(prompt + targets[:-1], device=model.device)
    end = len(prompt)
    out = model(ids[None, :end], use_cache=True, logits_to_keep=1)
    scores = out.logits.new_empty((len(targets), out.logits.shape[-1]))
    scores[0].copy_(out.logits[0, -1])
    for i, token in enumerate(ids[end:], 1):
        if out.cache is None:
            raise ValueError("native HF model returned no decode cache")
        out = model(token.view(1, 1), cache=out.cache, use_cache=True, logits_to_keep=1)
        scores[i].copy_(out.logits[0, -1])
    return scores


def distribution_metrics(
    reference: torch.Tensor, candidate: torch.Tensor
) -> tuple[int, list[float]]:
    """Full-vocab argmax agreement and per-token KL(reference||candidate), in nats."""
    matches = int((reference.argmax(-1) == candidate.argmax(-1)).sum())
    kl = []
    # Limit FP64 temporaries to a few vocabulary rows regardless of continuation length.
    for a, b in zip(reference.split(4), candidate.split(4), strict=True):
        p, q = a.double().log_softmax(-1), b.double().log_softmax(-1)
        values = (p.exp() * (p - q)).sum(-1)
        if not values.isfinite().all():
            raise ValueError("nonfinite full-vocabulary KL")
        kl.extend(values.tolist())
    return matches, kl


def summary(matches: int, kl: list[float]) -> dict:
    return {
        "rows": len(kl),
        "top1_matches": matches,
        "top1_agreement": matches / len(kl),
        "mean_kl_reference_to_candidate_nats": sum(kl) / len(kl),
        "max_kl_reference_to_candidate_nats": max(kl),
    }


if __name__ == "__main__":
    with torch.no_grad():
        app()
