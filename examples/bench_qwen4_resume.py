"""Measure a short Qwen4 suffix with the same cached prefix on each route."""

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Annotated

import torch
import typer
from bench_qwen4_prefill import CAPACITY, prompts

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance
from mega_decode.megakernel.device import current_device, hardware
from mega_decode.qwen4 import chat


def main(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    corpus: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    json_out: Path,
    backend: str = chat.DEFAULT_BACKEND,
):
    if backend not in {"megakernel", "megakernel-spec"}:
        raise typer.BadParameter("choose megakernel or megakernel-spec", param_hint="--backend")
    device = current_device()
    if hardware(device).gb10:
        capacity, prefix = 16384, 3072
        lengths = (2, 3) if backend == "megakernel" else (6, 7)
    else:
        capacity, prefix = CAPACITY, 256
        lengths = (1, 8, 16, 32, 48, 64, 80, 96, 128)
    options = chat.check_options(
        str(checkpoint), backend, capacity, 0.0, False, None, None, device=device
    )
    model = chat.load_chat_model(checkpoint, options, device=device)
    conversation = driver.Chat(model)
    driver.prepare(conversation, options.sampling)
    size = max(2048, prefix + max(lengths))
    ids = prompts(model.tokenizer, corpus.read_text(encoding="utf-8-sig"), [size])[size]
    threshold = model.backend.BATCH_PREFILL_MIN_TOKENS
    # The forced replay cutoff still leaves the common prefix on the batched path.
    cutoffs = {"auto": threshold, "batched": 0, "replay": max(lengths) + 1}
    samples = {route: {n: [] for n in lengths} for route in cutoffs}
    hashes = {route: {} for route in cutoffs}
    warmed_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for r in range(6):  # first visit warms every exact (suffix, route) pair
        order = lengths[r:] + lengths[:r]
        for i, n in enumerate(order if r % 2 else reversed(order)):
            for route in cutoffs if (i + r) % 2 else reversed(cutoffs):
                model.backend.BATCH_PREFILL_MIN_TOKENS = cutoffs[route]
                conversation.restart()
                conversation.prefill(ids[:prefix])
                full = ids[: prefix + n]
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                logits, count = conversation.prefill(full)
                torch.cuda.synchronize(device)
                ms = 1000 * (time.perf_counter() - start)
                assert count == n and logits.isfinite().all()
                digest = hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()
                assert digest == hashes[route].setdefault(n, digest)
                if r:
                    samples[route][n].append(ms)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == warmed_graphs
    # On Spark the two probes straddle the intended cutoff. Check the default against
    # both forced routes independently of the backend's configured threshold.
    boundary = lengths[-1] if model.backend.gb10 else threshold
    for n in lengths:
        assert hashes["auto"][n] == hashes["replay" if n < boundary else "batched"][n]
    result = provenance(
        {"benchmark": Path(__file__), "chat": Path(chat.__file__)},
        {
            "checkpoint": checkpoint.name,
            "backend": backend,
            "capacity": capacity,
            "prefix": prefix,
        },
        device=model.device,
    )
    result.update(
        batch_min_tokens=threshold,
        warmed_graphs=warmed_graphs,
        raw_ms=samples,
        median_ms={
            route: {n: statistics.median(ms) for n, ms in rows.items()}
            for route, rows in samples.items()
        },
        last_logits_sha256=hashes,
        prefix_and_suffix_ids_sha256=hashlib.sha256(
            torch.tensor(ids[: prefix + max(lengths)], dtype=torch.int32, device="cpu")
            .numpy()
            .tobytes()
        ).hexdigest(),
    )
    json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["median_ms"], indent=2))


if __name__ == "__main__":
    typer.run(main)
