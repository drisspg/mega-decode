"""Glimmer-1.5: chain vs. best-first tree, greedy or sampled, at the same 16-row budget.

Run with the target and assistant cached and a GPU reserved. Prefill and capture
are untimed. Fixed-position graphs reset the same anchor and position on device;
live graphs advance freely and include the host's per-block token readback.
"""

import json
from pathlib import Path
from unittest.mock import patch

import torch
import typer

from mega_decode.glimmer import chat, serve
from mega_decode.glimmer.runner import GlimmerStep, GlimmerTreeStep
from mega_decode.megakernel.bench_support import (
    benchmark_cuda_graph_stats,
    capture,
    graph_rounds,
    provenance,
    wall_seconds,
)
from mega_decode.megakernel.chat import sample
from mega_decode.runtime import profile

# Temperature 1.5 was chosen on the first six prompts in a chain-trace replay.
# The last three prompts were held out. Freeze the rendered date for repeatability.
CASES = (
    (
        "dev",
        "merge",
        "low",
        (
            "Write a Python function to merge overlapping half-open integer intervals without "
            "mutating the input. Explain the edge cases and include four pytest tests."
        ),
    ),
    (
        "dev",
        "sql",
        "low",
        (
            "In PostgreSQL, events(user_id, ts) has one row per page view. Return each user's "
            "longest streak of consecutive active UTC dates, counting a date once. Give SQL, "
            "explain how it works, and show a small example."
        ),
    ),
    (
        "dev",
        "garden",
        "low",
        (
            "Draft a warm 250-word letter to neighbors inviting them to help turn an empty lot "
            "into a community garden. Include a weekend plan and address concerns about noise."
        ),
    ),
    (
        "dev",
        "tides",
        "low",
        (
            "Explain to a curious twelve-year-old why many coasts have two high tides a day and "
            "why tides vary with the Moon's phase. Use an analogy, then say where it breaks down."
        ),
    ),
    (
        "dev",
        "dice",
        "high",
        (
            "A fair die is rolled until the first 6. Given that no 1 occurred before the 6, what "
            "is the expected total number of rolls? Derive the answer and give a second way to "
            "check it."
        ),
    ),
    (
        "dev",
        "ferry",
        "high",
        (
            "Five hikers take 1, 3, 6, 8 and 12 minutes to cross a bridge at night. At most two "
            "can cross together, at the slower person's pace. They share a single lantern that "
            "must accompany each crossing. Find a fastest schedule and justify optimality."
        ),
    ),
    (
        "test",
        "rust",
        "low",
        (
            "Implement a fixed-capacity circular buffer in safe Rust for a generic non-Copy type, "
            "overwriting the oldest value when full. Show push and pop, a usage example, and one "
            "wraparound test."
        ),
    ),
    (
        "test",
        "train",
        "low",
        (
            "Write a 250-word story in the first person about a train conductor finding an "
            "unopened postcard from the future. Keep the tone understated and make the last "
            "sentence change the meaning of the first."
        ),
    ),
    (
        "test",
        "tiles",
        "high",
        (
            "How many ways can a 2 by 10 board be tiled with dominoes and 2 by 2 squares if at "
            "least one square must be used? Explain your recurrence and verify the first few "
            "cases by hand."
        ),
    ),
)


def fixed(model, steps, ids, sampling):
    anchor = model.prefill(ids, 0).argmax().reshape(1)
    token = torch.empty_like(anchor)
    pos = token.new_empty(1, dtype=torch.int32)
    out = token.new_empty(17)

    def replay(step):
        token.copy_(anchor)
        pos.fill_(len(ids) - 1)
        step(token, pos, out, sampling)

    graphs = {
        name: capture(lambda step=step: replay(step), 1, device=model.device)
        for name, step in steps.items()
    }
    # Check the exact history being timed. The winning path can differ in
    # length, so re-feed each independently to the ordinary linear verifier.
    start = anchor.new_tensor([len(ids)])
    for name, captured in graphs.items():
        captured.graph.replay()
        count, *words = out.tolist()
        assert 1 <= count <= 16
        assert pos.item() == len(ids) - 1 + count and token.item() == words[count - 1]
        if sampling.temperature > 0:
            continue
        block = anchor.new_zeros(16)
        block[0] = anchor[0]
        block[1:count] = out[1:count]
        logits, _ = steps["chain"].target(block, start)
        assert logits[:count].argmax(-1).tolist() == words[:count], (len(ids), name)
    for r, name, graph in graph_rounds(graphs, 2):
        stats = benchmark_cuda_graph_stats(graph, num_iters=30, warmup_iters=5)
        print(
            "fixed",
            len(ids),
            r,
            name,
            "p05/50/95 ms",
            *(round(t / 1000, 3) for t in stats.quantiles_us),
            flush=True,
        )


def live(model, steps, prompts, rounds, cap, sampling):
    token = model.prefill(prompts[0][-1], 0).argmax().reshape(1)
    pos = token.new_full((1,), len(prompts[0][-1]) - 1, dtype=torch.int32)
    out = token.new_empty(17)
    graphs = {
        name: capture(lambda step=step: step(token, pos, out, sampling), 1, device=model.device)
        for name, step in steps.items()
    }

    def generate(inputs):
        graph, tokens = inputs
        counts = []
        while len(tokens) < cap and tokens[-1] not in model.stops:
            graph.replay()
            count, *block = out.tolist()
            assert 1 <= count <= 16
            counts.append(count)
            for word in block[:count]:
                tokens.append(word)
                if word in model.stops or len(tokens) == cap:
                    break
        return counts

    torch.manual_seed(719)  # The timed replays above drew a varying number of samples.
    totals = {}
    for r in range(rounds):
        for i, (split, case, ids) in enumerate(prompts):
            results = {}
            order = list(graphs) if (r + i) % 2 == 0 else list(reversed(graphs))
            for name in order:
                token.copy_(sample(model.prefill(ids, 0).reshape(1, -1), sampling))
                pos.fill_(len(ids) - 1)
                tokens = [token.item()]
                counts, seconds = wall_seconds(
                    model.device, generate, (graphs[name].graph, tokens)
                )
                assert pos.item() == len(ids) - 1 + sum(counts)
                results[name] = tokens
                # Acceptance counts every full verify, including the last. Only
                # returned tokens after the first prefill prediction count for speed.
                emitted = len(tokens) - 1 - int(len(tokens) > 1 and tokens[-1] in model.stops)
                accepted = sum(counts) - len(counts)
                for group in ("all", split):
                    total = totals.setdefault((r, group, name), [0, 0, 0, 0.0])
                    total[0] += emitted
                    total[1] += len(counts)
                    total[2] += accepted
                    total[3] += seconds
                print(
                    "turn",
                    r,
                    case,
                    name,
                    emitted,
                    len(counts),
                    accepted,
                    round(seconds, 4),
                    flush=True,
                )
            if sampling.temperature <= 0 and results["chain"] != results["tree"]:
                n = next(
                    i
                    for i, pair in enumerate(zip(results["chain"], results["tree"], strict=True))
                    if pair[0] != pair[1]
                )
                raise AssertionError(f"{case} differs at token {n}")
    print("round split method emitted steps accepted drafts/step ms/step ms/token tok/s")
    for (r, group, name), (n, k, a, seconds) in sorted(totals.items()):
        print(
            r,
            group,
            name,
            n,
            k,
            a,
            f"{a / k:.4f} {seconds * 1000 / k:.3f} {seconds * 1000 / n:.3f} {n / seconds:.2f}"
            if n
            else "no decoded tokens",
        )
    if sampling.temperature <= 0:
        print("PASS identical greedy tokens across", rounds * len(prompts), "pairs")


@torch.no_grad()
def main(rounds: int = 2, cap: int = 512, precision: str = "nvfp4", temperature: float = 0.0):
    if rounds < 1 or not 2 <= cap <= 2048:
        raise typer.BadParameter("Need positive rounds and 2..2048 tokens")
    if precision not in ("bf16", "nvfp4"):
        raise typer.BadParameter("Choose bf16 or nvfp4", param_hint="--precision")
    torch.manual_seed(719)
    config = profile(
        "glimmer",
        precision=precision,
        kv_cache="bf16",
        temperature=temperature,
        verify_tokens=16,
        max_len=4096,
    )
    print(
        json.dumps(
            provenance(
                {"bench": Path(__file__).resolve()},
                {
                    "rounds": rounds,
                    "cap": cap,
                    "precision": precision,
                    "temperature": temperature,
                    "revisions": [chat.NVFP4_REVISION, chat.NVFP4_ASSISTANT_REVISION]
                    if precision == "nvfp4"
                    else [chat.REVISION, chat.ASSISTANT_REVISION],
                },
                device=config.device,
            )
        )
    )
    model = config.load().model
    decode = model.backend.decode
    steps = {
        "chain": GlimmerStep(decode.target, decode.drafter),
        "tree": decode.tree or GlimmerTreeStep(decode.target, decode.drafter),
    }
    prompts = []
    with patch.object(serve, "CURRENT_DATE", "2026-12-21"):
        for split, case, effort, text in CASES:
            model.effort = effort
            ids = model.prompt_ids([{"role": "user", "content": text}])
            assert len(ids) + cap + 16 <= model.max_len
            prompts.append((split, case, ids))
    short = prompts[0][-1]
    sampling = config.settings.sampling
    fixed(model, steps, short, sampling)
    # Repeated text is only for isolating the cost of reading a long history.
    fixed(model, steps, (short * (3072 // len(short) + 1))[:3072], sampling)
    # The fixed graphs replay for a wall-clock time, so sampling leaves the RNG anywhere.
    torch.manual_seed(719)
    live(model, steps, prompts, rounds, cap, sampling)


if __name__ == "__main__":
    typer.run(main)
