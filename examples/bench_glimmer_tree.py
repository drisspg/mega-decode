"""Glimmer-1.5: chain vs. best-first tree, greedy or sampled, at the same 16-row budget.

Run with the target and assistant cached and a GPU reserved. Prefill and capture
are untimed. Fixed-position graphs reset the same anchor and position on device;
live graphs advance freely and include the host's per-block token readback.

By default the prompts are short and full attention stays unsplit. ``--context N`` instead puts
about N tokens of the Python standard library before each question. Both arms split full
attention from 4,096 cached tokens on B200-class GPUs and 8,192 on Spark, as chat does.
"""

import json
import random
import sysconfig
from pathlib import Path
from statistics import quantiles
from typing import Annotated, Literal
from unittest.mock import patch

import typer

from mega_decode.command_line import check_arguments


def main(
    rounds: Annotated[int, typer.Option(min=1)] = 2,
    cap: Annotated[int, typer.Option(min=2, max=2048)] = 512,
    precision: Literal["bf16", "nvfp4"] = "nvfp4",
    temperature: float = 0.0,
    context: Annotated[
        list[int] | None,
        typer.Option(help="tokens of source code before each question; repeatable"),
    ] = None,
):
    torch.manual_seed(719)
    config = profile(
        "glimmer",
        precision=precision,
        kv_cache="bf16",
        temperature=temperature,
        verify_tokens=16,
        # Room for the question, the chat template and the reply after a long document.
        max_len=max(context) + cap + 256 if context else 4096,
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
                    "context": context,
                    "revisions": [chat.NVFP4_REVISION, chat.NVFP4_ASSISTANT_REVISION]
                    if precision == "nvfp4"
                    else [chat.REVISION, chat.ASSISTANT_REVISION],
                },
                device=config.device,
            )
        )
    )
    model = config.load().model
    if context and (model.long_prefix is None or min(context) < model.long_prefix):
        raise typer.BadParameter(
            f"needs split attention, which starts at {model.long_prefix}", param_hint="--context"
        )
    decode = model.backend.decode
    steps = {
        "chain": GlimmerStep(decode.target, decode.drafter),
        "tree": decode.tree or GlimmerTreeStep(decode.target, decode.drafter),
    }
    sampling = config.settings.sampling
    with patch.object(serve, "CURRENT_DATE", "2026-12-21"):
        if context:
            model.effort = "low"
            if not steps["tree"].select(True):
                raise typer.BadParameter("this GPU's tree has no split", param_hint="--context")
            steps["chain"].target.layers.split = True
            for length in context:
                prompts = long_prompts(model, length)
                print("context", length, "prompt tokens", [len(ids) for *_, ids in prompts])
                fixed(model, steps, prompts[0][-1], sampling)
                live(model, steps, prompts, rounds, cap, sampling)
            return
        prompts = []
        for split, case, effort, text in CASES:
            model.effort = effort
            ids = model.prompt_ids([{"role": "user", "content": text}])
            assert len(ids) + cap + 16 <= model.max_len
            prompts.append((split, case, ids))
    short = prompts[0][-1]
    fixed(model, steps, short, sampling)
    # Repeated text is only for isolating the cost of reading a long history.
    fixed(model, steps, (short * (3072 // len(short) + 1))[:3072], sampling)
    live(model, steps, prompts, rounds, cap, sampling)


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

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

# (first module of the document, question about it). The document continues with the modules
# that follow in path order, so each prompt has its own prefix at every length.
LONG_CASES = (
    ("argparse.py", "Write pytest tests for the trickiest behavior of this first module."),
    ("asyncio/base_events.py", "Explain how this event loop runs callbacks, timers and I/O."),
    ("email/_header_value_parser.py", "Review this parser: name three risks and suggest fixes."),
    ("http/client.py", "Write a short tutorial on the connection states in this first module."),
    ("pydoc_data/topics.py", "Teach a newcomer the assert, assignment and import statements."),
    ("pickletools.py", "Write a story in which an archaeologist deciphers one of these opcodes."),
    ("statistics.py", "Implement a streaming mean, variance and median in this module's style."),
    ("typing.py", "Draft a letter to the maintainers proposing how to simplify this module."),
)


def long_prompts(model, context: int) -> list[tuple[str, str, list[int]]]:
    root = Path(sysconfig.get_path("stdlib"))
    files = sorted(
        path
        for path in root.rglob("*.py")
        if not {"site-packages", "test", "tests", "idlelib", "lib2to3"} & {*path.parts}
    )
    prompts = []
    for name, question in LONG_CASES:
        first = files.index(root / name)
        text, wanted = [], 8 * context  # More characters than the tokens can hold.
        for path in files[first:] + files[:first]:
            text.append(f"# {path.relative_to(root)}\n{path.read_text(errors='replace')}")
            wanted -= len(text[-1])
            if wanted < 0:
                break
        words = model.tokenizer.encode("\n".join(text), add_special_tokens=False)[:context]
        content = f"{model.tokenizer.decode(words)}\n\n{question}"
        ids = model.prompt_ids([{"role": "user", "content": content}])
        prompts.append(("long", name, ids))
    return prompts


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
        verified = logits[:count].argmax(-1).tolist()
        # Past the first four rows a split chain can use larger key ranges than the tree.
        exact = 4 if steps["chain"].target.layers.split else count
        assert verified[:exact] == words[:count][:exact], (len(ids), name)
        if verified != words[:count]:
            print("fixed", len(ids), name, "differs from the linear verifier after row 4")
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
    totals, turns, differ = {}, {}, []
    for i, (split, case, ids) in enumerate(prompts):
        # Decode only writes rows past the prompt, so every arm and round can share its prefill.
        logits = model.prefill(ids, 0).reshape(1, -1)
        for r in range(rounds):
            results = {}
            order = list(graphs) if (r + i) % 2 == 0 else list(reversed(graphs))
            for name in order:
                token.copy_(sample(logits, sampling))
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
                turns.setdefault(case, {}).setdefault(name, []).append((emitted, seconds))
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
                same = [a == b for a, b in zip(results["chain"], results["tree"])]
                differ.append((case, r, len(ids) + same.index(False)))
    print("round split method emitted steps accepted drafts/step ms/step ms/token tok/s")
    pooled = {}
    for (r, group, name), total in sorted(totals.items()):
        pooled[group, name] = [a + b for a, b in zip(pooled.get((group, name), [0] * 4), total)]
        report(r, group, name, total)
    for (group, name), total in sorted(pooled.items()):
        report("sum", group, name, total)
    gain, low, high = speedup(turns)
    print(f"tree over chain tok/s {gain:+.1%}, 95% interval {low:+.1%} to {high:+.1%}")
    if sampling.temperature <= 0:
        pairs = rounds * len(prompts)
        print(f"identical greedy tokens in {pairs - len(differ)} of {pairs} pairs; not {differ}")
        # The splits of a chain's row depend on its place in the block, so past the switch
        # the arms can round a close choice differently.
        assert steps["chain"].target.layers.split or not differ


def report(r, group, name, total):
    n, k, a, seconds = total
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


def speedup(turns, draws: int = 10_000) -> tuple[float, float, float]:
    """The pooled throughput gain and its bootstrap interval, resampling the prompts and then
    each prompt's rounds: per arm where they sample, but equal rounds of a greedy prompt only
    repeat its timing."""

    def gain(picked) -> float:
        rate = {}
        for name in ("chain", "tree"):
            tokens, seconds = map(sum, zip(*(turn for arms in picked for turn in arms[name])))
            rate[name] = tokens / seconds
        return rate["tree"] / rate["chain"] - 1

    rng = random.Random(719)
    cases = list(turns.values())
    resampled = [
        gain(
            [
                {name: rng.choices(rounds, k=len(rounds)) for name, rounds in arms.items()}
                for arms in rng.choices(cases, k=len(cases))
            ]
        )
        for _ in range(draws)
    ]
    cuts = quantiles(resampled, n=40)
    return gain(cases), cuts[0], cuts[-1]


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
