"""Record or replay Glimmer's GB300 prefill on the cached targets and assistants."""

import importlib.metadata
import json
import subprocess
from pathlib import Path

import torch
import typer

from examples.bench_glimmer_prefill import REVISIONS, Arm, digest, load, repeat
from mega_decode.glimmer import chat, prefill
from mega_decode.megakernel.device import current_device

FIXTURE = Path(__file__).with_name("glimmer_prefill_gb300.json")
CHUNKS = (
    (17,),
    (1024,),
    (1025,),
    (1039,),
    (1040,),
    (1041,),
    (1217,),
    (2047,),
    (2048,),
    (1024, 1024),
    (1, 2048),
    (2048, 1),
    (2048, 15),
)


def replay(arm: Arm, ids: list[int], chunks: tuple[int, ...]) -> dict[str, str]:
    length = sum(chunks)
    views = {
        f"{owner}/plane{i}": t
        for owner, cache in (("target", arm.cache), ("draft", arm.draft.cache))
        for i, t in enumerate(cache.session_views(length))
    }
    for plane in views.values():
        plane.zero_()
    taps = []
    start = 0
    captured = arm.slot.graph is not None
    if captured != (arm.cache.kv_format == "bf16"):
        raise RuntimeError(f"unexpected Glimmer prefill route for {arm.cache.kv_format} KV")
    commit = prefill.context(arm.draft.weights, arm.draft.cache)

    def observe(features, positions, *, kernels):
        taps.append(features.clone())
        commit(features, positions, kernels=kernels)

    for size in chunks:
        part = ids[start : start + size]
        if captured:
            logits = arm.feed(part, start)
            taps.append(arm.slot.binding.features[:size].clone())
        else:
            logits = prefill.prompt(
                arm.weights,
                arm.cache,
                part,
                start,
                chunk_size=chat.CHUNK,
                taps=arm.draft.taps,
                commit=observe,
                binding=arm.slot.binding,
            )
        start += size
    return {
        "logits": digest(logits),
        "taps": digest(torch.cat(taps)),
        **{name: digest(plane) for name, plane in views.items()},
    }


def main(record: bool = typer.Option(False, "--record", help="Replace the checked-in fixture.")):
    device = current_device()
    gpu = torch.cuda.get_device_properties(device)
    if "GB300" not in gpu.name or gpu.multi_processor_count != 152:
        raise ValueError(
            f"Expected a 152-SM GB300, got {gpu.name} ({gpu.multi_processor_count} SMs)"
        )
    if record and subprocess.check_output(
        ["git", "status", "--porcelain", "--", ":/src"], cwd=Path(chat.__file__).parent
    ):
        raise ValueError("Commit the changes under src/ before recording a fixture")
    if prefill.flash_attention(device) is None:
        raise ValueError("The GB300 prefill fixture requires FlashAttention-4")
    packages = (
        "torch",
        "triton",
        "nvidia-cuda-runtime",
        "nvidia-cublas",
        "nvidia-cudnn-cu13",
        "nvidia-cutlass-dsl",
        "flash-attn-4",
    )
    metadata = {
        "gpu": gpu.name,
        "sms": gpu.multi_processor_count,
        "revisions": REVISIONS,
        "versions": {p: importlib.metadata.version(p) for p in packages},
    }
    cases = {"+".join(map(str, chunks)): chunks for chunks in CHUNKS}
    if not record:
        fixture = json.loads(FIXTURE.read_text())
        for key, current in metadata.items():
            if fixture[key] != current:
                raise ValueError(f"{key}: recorded {fixture[key]}, now {current}")
    capacity = max(map(sum, CHUNKS))
    arms, prompt = load(capacity)
    if record:
        fixture = {
            **metadata,
            # Stable when the fixture and the source change are committed together.
            "src_tree": subprocess.check_output(
                ["git", "rev-parse", "HEAD:src"], cwd=Path(chat.__file__).parent, text=True
            ).strip(),
            "prompt_ids": prompt,
            "hashes": {name: {} for name in arms},
        }
    ids = repeat(fixture["prompt_ids"], capacity)
    hashes = fixture["hashes"]
    if not record and (
        arms.keys() != hashes.keys() or any(row.keys() != cases.keys() for row in hashes.values())
    ):
        raise ValueError("expected all checkpoint, cache and chunk combinations")
    for name, arm in arms.items():
        for key, chunks in cases.items():
            observed = replay(arm, ids, chunks)
            if record:
                hashes[name][key] = observed
            elif observed != (expected := hashes[name][key]):
                changed = [
                    k
                    for k in observed.keys() | expected.keys()
                    if observed.get(k) != expected.get(k)
                ]
                raise ValueError(f"{name} {key}: changed {changed}")
        print(
            f"{'Recorded' if record else 'Matched'} {name} in all {len(cases)} chunkings "
            f"({'captured' if arm.slot.graph is not None else 'eager'})",
            flush=True,
        )
    if record:
        FIXTURE.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    typer.run(main)
