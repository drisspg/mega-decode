"""Time one greedy Glimmer T16 chain verification step at each fixed prefix on an idle GPU."""

import json
from pathlib import Path
from statistics import median
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(
    context: Annotated[
        list[int] | None,
        typer.Option(
            help="prefix lengths to time a step after, besides the prompt's; repeatable "
            "(default 2048,8192,16384)"
        ),
    ] = None,
    rounds: Annotated[
        int, typer.Option(min=1, help="timing rounds; their median is reported")
    ] = 8,
    iters: Annotated[int, typer.Option(min=1, help="timed replays per round")] = 7,
    seed: int = 719,
) -> None:
    contexts = context or [2048, 8192, 16384]
    # The timed step appends a block after the prefix, in the profile's default cache.
    limit = DEFAULT_MAX_LEN - BLOCK
    if not all(1 <= n <= limit for n in contexts):
        raise typer.BadParameter(f"expected 1 .. {limit}", param_hint="--context")
    torch.manual_seed(seed)
    model = profile("glimmer", temperature=0, verify_tokens=16).load().model
    ids = model.prompt_ids([{"role": "user", "content": "Write a prime sieve in Python."}])
    step = model.backend.decode
    step.tree = (
        None  # Time the chain at every prefix; examples/bench_glimmer_tree.py times the tree.
    )
    assert isinstance(step.target.layers.op, TargetKernel) and step.target.fast_head
    assert len(step.target.layers.layers) == 52 and len(step.drafter.weights.layers) == 5
    assert step.drafter.head is not None  # One selector launch, as in every B200 chat.
    anchor = torch.empty(1, device=model.device, dtype=torch.long)
    start = torch.empty(1, device=model.device, dtype=torch.int32)
    token, pos = torch.empty_like(anchor), torch.empty_like(start)
    out = anchor.new_empty(1 + step.tokens_per_step)

    def run() -> None:
        # Include both resets in replay. The step overwrites the same cache suffix.
        token.copy_(anchor)
        pos.copy_(start)
        step(token, pos, out, GREEDY)

    def host_commits() -> list[int]:
        # Check the target argmax and acceptance against ordinary reductions.
        # Only tentative rows change; replay overwrites them from the same anchor.
        position = start.long() + 1
        drafts = step.drafter.propose(anchor, position)
        logits, _ = step.target(torch.cat((anchor, drafts)), position)
        verified = logits.argmax(-1).tolist()
        for i, draft in enumerate(drafts.tolist()):
            if draft != verified[i]:
                return verified[: i + 1]
        return verified

    prefixes = (len(ids), *contexts)
    sources = {p.stem: p for p in Path(__file__).parent.glob("*.py")}
    sources["spec"] = Path(__file__).parents[1] / "megakernel" / "spec.py"
    arguments = {"prefixes": prefixes, "rounds": rounds, "iters": iters, "seed": seed}
    print(json.dumps(provenance(sources, arguments, device=model.device)))
    print(torch.cuda.get_device_properties(model.device))
    print(f"Useful BF16 matrix bytes/step: {MATRIX_BYTES:,} (not DRAM traffic)")
    graphs = {}
    for length in prefixes:
        # Launch the variant the chat would for a run starting at this prefix.
        long = model.long_prefix is not None and length >= model.long_prefix
        model.use_long(long)
        prefix = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
        anchor.copy_(model.prefill(prefix, 0).argmax().reshape(1))
        start.fill_(length - 1)
        committed = host_commits()
        count = len(committed)
        out.fill_(-1)
        run()
        assert out.tolist()[: count + 1] == [count, *committed]
        if long not in graphs:
            graphs[long] = capture(run, reps=1, device=model.device, warmup=2)
        captured = graphs[long]
        out.fill_(-1)
        captured.graph.replay()
        assert out.tolist()[: count + 1] == [count, *committed]

        settle([captured], 1.5)
        samples = []
        for _ in range(rounds):
            stats = benchmark_cuda_graph_stats(captured, num_iters=iters, warmup_iters=1)
            samples.append(round(stats.median_us / 1000, 5))
        ms = median(samples)
        assert out.tolist()[: count + 1] == [count, *committed]
        assert pos.item() == length - 1 + count and token.item() == committed[-1]
        print(
            f"prefix={length} anchor={anchor.item()} committed={committed} "
            f"step_ms={ms:.5f} useful_BF16_TB/s={MATRIX_BYTES / ms / 1e9:.3f} "
            f"round_ms={samples}",
            flush=True,
        )


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

from mega_decode.glimmer.chat import BLOCK, DEFAULT_MAX_LEN
from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.megakernel.bench_support import (
    benchmark_cuda_graph_stats,
    capture,
    provenance,
    settle,
)
from mega_decode.megakernel.sampling import GREEDY
from mega_decode.runtime import profile

# Official BF16 checkpoints: one pass over 52 target and 5 draft layers, the shared
# LM head twice, the tap projection and the draft K/V projections again at commit.
# DFlash-2 adds two convolution projections per layer and the selector's hidden projection.
MATRIX_BYTES = 60_954_902_528 + 2 * 6656 * (5 * 2 * 1664 + 256)


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
