"""Warm Glimmer prefill on the pinned targets and their DFlash-2 assistants.

Times include the prompt upload, all context commits, final logits and greedy seed.
They exclude loading, tokenization and decode. BF16 weights with NVFP4 KV are a
cache-cost control only: Glimmer does not serve that combination.
"""

import hashlib
import json
import os
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from unittest.mock import patch

import torch
import typer
from huggingface_hub import constants
from huggingface_hub.errors import LocalEntryNotFoundError

from mega_decode import runtime
from mega_decode.glimmer import (
    chat,
    dflash,
    modelopt,
    prefill,
    prefill_gemm,
    prefill_kv,
    prefill_projections,
    prefill_rows,
    ref,
)
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance
from mega_decode.megakernel.device import current_device
from tools.verify.real import FIRST, user

LENGTHS = [512, 1024, 2048, 8192, 32768, 131072]
REVISIONS = {
    "bf16": [chat.REVISION, chat.ASSISTANT_REVISION],
    "nvfp4": [chat.NVFP4_REVISION, chat.NVFP4_ASSISTANT_REVISION],
}


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


@dataclass(frozen=True)
class Arm:
    weights: ref.Weights
    cache: ref.Cache
    draft: dflash.DFlash
    slot: prefill.Slot

    def feed(self, ids: list[int], start: int = 0) -> torch.Tensor:
        logits = self.slot.prefill(self.cache, ids, start, draft_cache=self.draft.cache)
        driver.sample(logits, driver.GREEDY)
        return logits


def load(capacity: int) -> tuple[dict[str, Arm], list[int]]:
    """Share one weight copy and one write-only draft cache between each pair of arms."""
    driver.quiet_libraries()
    arms = {}
    ids = None
    for precision, (target_rev, draft_rev) in REVISIONS.items():
        profile = runtime.profile(
            "glimmer", precision=precision, temperature=0, reasoning_effort="low", max_len=capacity
        )
        # Both the target and the separately resolved assistant must already be cached.
        try:
            with patch.object(constants, "HF_HUB_OFFLINE", True):
                checkpoint = chat.checkpoint_dir(
                    profile.checkpoint,
                    revision=target_rev,
                    options=profile.settings,
                )
                model = chat.load_chat_model(checkpoint, profile.settings, device=profile.device)
        except LocalEntryNotFoundError as error:
            assistant = chat.NVFP4_ASSISTANT if precision == "nvfp4" else chat.ASSISTANT
            raise ValueError(
                f"Cache {profile.checkpoint}@{target_rev} and {assistant}@{draft_rev} first"
            ) from error
        prompt = model.prompt_ids([user(FIRST)])
        if ids is not None and ids != prompt:
            raise ValueError("target tokenizers disagree on the prompt")
        ids = prompt
        arms[f"{precision}/bf16"] = Arm(
            model.weights, model.cache, model.drafter, model.prefill_slot
        )
        cache = ref.Cache.empty(model.weights.config, capacity, device=model.device, kv="nvfp4")
        binding = prefill.for_serving(model.weights, model.drafter.weights, kv="nvfp4")
        slot = binding.capture(cache, model.drafter.cache)
        arms[f"{precision}/nvfp4"] = Arm(model.weights, cache, model.drafter, slot)
    return arms, ids


def repeat(ids: list[int], n: int) -> list[int]:
    return (ids * ((n + len(ids) - 1) // len(ids)))[:n]


@contextmanager
def phases(weights: ref.Weights) -> Iterator[None]:
    """Annotate only the diagnostic run, not the timed path."""

    # The first bound operand aliases the checkpoint's storage, even when
    # the GEMM reads packed codes through a differently typed view.
    def address(weight: modelopt.Projection) -> int:
        return (weight if isinstance(weight, torch.Tensor) else weight.weight).data_ptr()

    projections = {
        address(getattr(layer, field)): name
        for layer in weights.layers
        for name, (field, _, _) in ref._projections(weights.config).items()
    }
    linear = prefill.KERNELS.linear

    def projection(x: torch.Tensor, w: modelopt.Projection) -> torch.Tensor:
        if (name := projections.get(address(w))) is None:  # Draft belongs to dflash_context.
            return linear(x, w)
        with torch.profiler.record_function(f"prefill/{name}"):
            return linear(x, w)

    with ExitStack() as stack:

        def mark(module, name: str, phase: str | Callable) -> None:
            original = getattr(module, name)

            def wrapped(*args, **kwargs):
                label = phase(*args, **kwargs) if callable(phase) else phase
                with torch.profiler.record_function(f"prefill/{label}"):
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(module, name, wrapped))

        def group_phase(_, x, group: prefill_projections.Group, buffers) -> str:
            if len(group.op.widths) > 1:
                return "self_attn.inputs"
            if isinstance(group.op.epilogue, prefill_gemm.SwiGLU):
                return "mlp.gate_up_swiglu"
            return projections.get(address(group.outputs[0]), "dflash_context")

        mark(prefill_projections.Projections, "project", group_phase)
        mark(prefill, "spark_gate_up", "mlp.gate_up")
        mark(prefill, "spark_swiglu_down", "mlp.swiglu_down")
        mark(ref, "_forward", "rows_and_taps")
        mark(ref, "unpack_projection", "unpack")
        mark(modelopt, "quantize_nvfp4_activations", "activation_qdq")
        mark(prefill_projections.Projections, "encode", "activation_encode")
        mark(modelopt, "embedding", "embedding")
        mark(ref, "centered_norm", "centered_norm")
        ops = ref.Kernels(linear=projection, centered_norm=ref.centered_norm).compose_projections()
        stack.enter_context(patch.object(prefill, "KERNELS", ops))
        mark(prefill_rows.Rows, "swiglu", "mlp.swiglu")
        mark(prefill_rows.Rows, "prepare_angles", "qk_norm_rope_gate")
        for name in ("centered_norm", "post_norm", "post_pre"):
            mark(prefill_rows.Rows, name, "centered_norm")
        mark(ref, "attention", "qk_norm_rope_gate")
        mark(ref, "quantize_nvfp4_kv", "kv_write")
        mark(ref, "_write", "kv_write")
        mark(prefill_kv, "kv", "kv_write")
        mark(prefill, "_embed", "embedding")
        mark(ref.Cache, "dequantized", "kv_read")
        mark(prefill, "fa4", lambda q, k, v, left, **kw: "full" if left < 0 else "sliding")
        mark(
            ref,
            "varlen_attn",
            lambda *a, window_size, **kw: "full" if window_size[0] < 0 else "sliding",
        )
        mark(ref, "logits", "logits")
        mark(dflash, "prefill_context", "dflash_context")
        yield


def profile_chunk(arm: Arm, ids: list[int], start: int) -> dict[str, float]:
    """Sum device milliseconds by the innermost phase enclosing each CPU launch."""
    with torch.cuda.device(arm.weights.embed.device), phases(arm.weights):
        # Bind after installing markers: the production binding holds bound methods.
        binding = prefill.bind(arm.weights, arm.draft.weights, kv=arm.cache.kv_format)
        commit = prefill.context(arm.draft.weights, arm.draft.cache)
        with torch.profiler.profile() as prof:
            # Replay has no per-kernel host launches to annotate. Run exactly
            # the recorded body uncaptured for this diagnostic, never for timing.
            if arm.slot.graph is not None:
                binding.begin(start, len(ids))
                binding.ids[: len(ids)].copy_(torch.tensor(ids, dtype=torch.int32, device="cpu"))
                logits = prefill.chunk(
                    arm.weights,
                    arm.cache,
                    binding.ids,
                    binding.chunk,
                    arm.draft.taps,
                    commit,
                    binding.bound,
                )
            else:
                logits = prefill.prompt(
                    arm.weights,
                    arm.cache,
                    ids,
                    start,
                    chunk_size=chat.CHUNK,
                    taps=arm.draft.taps,
                    commit=commit,
                    binding=binding,
                )
            driver.sample(logits, driver.GREEDY)
    events = prof.profiler.kineto_results.events()
    device = torch.autograd.DeviceType
    cpu = (e for e in events if e.device_type() == device.CPU)
    stack = []
    launches = {}
    for event in sorted(cpu, key=lambda e: (e.start_ns(), -e.duration_ns())):
        while stack and stack[-1].end_ns() <= event.start_ns():
            stack.pop()
        if event.name().startswith("prefill/"):
            stack.append(event)
        # The CUDA runtime and its GPU activity share a CUPTI correlation ID.
        # Direct Triton launches have no linked PyTorch op (linked ID zero).
        if stack and event.name().startswith(
            ("cudaLaunch", "cuLaunch", "cudaMemcpy", "cudaMemset")
        ):
            launches[event.correlation_id()] = stack[-1].name().removeprefix("prefill/")
    sums = Counter()
    for event in events:
        if event.device_type() == device.CUDA and not event.is_user_annotation():
            label = launches.get(event.correlation_id(), "other")
            sums[label] += event.duration_ns() / 1e6
    down = "mlp.swiglu_down" if "mlp.swiglu_down" in sums else "mlp.down_proj"
    if not {"full", "sliding", "dflash_context", down} <= sums.keys():
        raise RuntimeError(f"incomplete prefill attribution: {sums}")
    return dict(sums)


@contextmanager
def co_tenants(uuid: str) -> Iterator[set[int]]:
    """Sample only outside the timed region: short prefills can be host-launch limited."""

    def other_pids() -> set[int]:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        )
        return set(map(int, out.split())) - {os.getpid()}

    pids = other_pids()
    yield pids
    pids.update(other_pids())


def measure(arm: Arm, prompt: list[int], expected: torch.Tensor, uuid: str) -> dict:
    device = arm.weights.embed.device
    with co_tenants(uuid) as pids:
        torch.cuda.reset_peak_memory_stats(device)
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        logits = arm.feed(prompt)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - start) * 1e3
    peak = torch.cuda.max_memory_allocated(device)
    if not torch.equal(logits.cpu().view(torch.int32), expected.view(torch.int32)):
        raise ValueError(f"logits changed at {len(prompt)} tokens")
    return {
        "ms": ms,
        "co_tenants": sorted(pids),
        "peak_bytes": peak,
        "temporary_bytes": peak - resident,
    }


def main(
    output: Path,
    length: Annotated[
        list[int] | None, typer.Option(help="Prompt length; repeat to select sizes.")
    ] = None,
    rounds: Annotated[int, typer.Option(min=2)] = 3,
    samples: Annotated[int, typer.Option(min=1, help="Timed prefills per arm per round.")] = 1,
    profile: bool = True,
):
    lengths = length or LENGTHS
    if min(lengths) <= 0 or len(set(lengths)) != len(lengths):
        raise ValueError("expected distinct positive lengths")
    device = current_device()
    gpu = torch.cuda.get_device_properties(device)
    uuid = f"GPU-{gpu.uuid}"
    capacity = max(max(lengths), chat.CHUNK)
    arms, base_ids = load(capacity)
    ids = repeat(base_ids, capacity)
    output_data = provenance(
        {"benchmark": Path(__file__), "prefill": Path(prefill.__file__)},
        {
            "rounds": rounds,
            "samples": samples,
            "lengths": lengths,
            "capacity": capacity,
            "chunk": chat.CHUNK,
            "revisions": REVISIONS,
        },
        device=device,
    )
    output_data.update(
        uuid=uuid,
        sms=gpu.multi_processor_count,
        ids_sha256=digest(torch.tensor(ids, device="cpu")),
    )
    results = output_data["lengths"] = {}
    for n in lengths:
        prompt = ids[:n]
        print(f"Warming {n} tokens", flush=True)
        expected = {name: arm.feed(prompt).cpu() for name, arm in arms.items()}
        if not all(t.isfinite().all() for t in expected.values()):
            raise ValueError(f"nonfinite logits at {n}")
        row = results[n] = {}
        row["rounds"] = []
        clean = []
        for r in range(rounds):
            times = {}
            for name in arms if r % 2 == 0 else reversed(arms):
                times[name] = [
                    measure(arms[name], prompt, expected[name], uuid) for _ in range(samples)
                ]
            row["rounds"].append(times)
            if any(t["co_tenants"] for runs in times.values() for t in runs):
                print(f"Discarding {n} round {r}: another compute process observed", flush=True)
            else:
                clean.append(times)
            output.write_text(json.dumps(output_data, indent=2) + "\n")
        # The insertion order of each round's arms records whether it ran forward or reversed.
        if len({tuple(s) for s in clean}) < 2:
            raise RuntimeError(f"missing clean forward/reverse rounds at {n}; retry on a free GPU")
        for name, arm in arms.items():
            durations = [t["ms"] for s in clean for t in s[name]]
            ms = statistics.median(durations)
            row[name] = {
                "ms": ms,
                "min_ms": min(durations),
                "max_ms": max(durations),
                "tokens_per_s": n * 1e3 / ms,
                "logits_sha256": digest(expected[name]),
            }
            print(f"{n} {name}: {ms:.2f} ms, {n * 1e3 / ms:.0f} tok/s", flush=True)
            if profile and n in (chat.CHUNK, max(lengths)):
                first = (n - 1) // chat.CHUNK * chat.CHUNK
                with co_tenants(uuid) as pids:
                    totals = profile_chunk(arm, prompt[first:], first)
                if pids:
                    raise RuntimeError(f"co-tenants during phase attribution: {pids}")
                row[name].update(chunk_start=first, phase_ms=totals)
        output.write_text(json.dumps(output_data, indent=2) + "\n")


if __name__ == "__main__":
    typer.run(main)
