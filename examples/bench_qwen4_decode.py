"""Replay four 64-token Qwen4 continuations from each backend's production prefill.

One checkpoint, two live CUDA graphs, fresh logical conversations and a 512-token cache.
Time Chat.generate's decode loop, including its readback; exclude the prefill seed and
count every committed token on the final replay (also those clipped from the response).
"""

import json
import statistics
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import torch
import typer

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance
from mega_decode.qwen4 import chat, geometry, mtp, ref

FIXTURE = Path(__file__).with_name("qwen4_trajectories.json")


@dataclass
class PretokenizedModel(chat.Qwen4ChatModel):
    """Use production prefill and warm-up with shared weights and pre-rendered IDs."""

    backend: chat.Megakernel | chat.MegakernelSpec
    stops: set[int]
    max_len: int = 512


def measure(conversation: driver.Chat, ids: list[int]) -> tuple[dict, float]:
    ends = []
    conversation.restart()
    reply = conversation.generate(
        ids, 64, driver.Sampling(), lambda tokens, elapsed: ends.append(len(tokens))
    )
    if reply.stopped or len(reply.tokens) != 64 or reply.prompt_tokens != len(ids):
        raise ValueError("expected a fresh non-stopping 64-token continuation")

    # No instrumentation inside the graph. The callbacks count visible IDs including the
    # prefill seed. Only the final replay can overrun; its complete rows still live on device.
    rows = conversation.decoder(driver.Sampling())[2].tolist()
    total = int(conversation.pos.item()) - (len(ids) - 1)
    boundaries = [0, *(end - 1 for end in ends[:-1]), total]
    per_replay = [b - a for a, b in pairwise(boundaries)]
    assert sum(row[0] for row in rows) == per_replay[-1]
    width = conversation.tokens_per_step()
    if width == 1:
        assert all(n == len(rows) for n in per_replay)
        steps = [1] * total
    else:
        assert len(rows) == 1 and all(1 <= n <= width for n in per_replay)
        steps = per_replay
    committed = reply.tokens[1 : 1 + boundaries[-2]] + [t for n, *ids in rows for t in ids[:n]]
    assert len(committed) == total and reply.tokens[1:] == committed[:63]
    assert not conversation.model.stops.intersection(committed)
    return {
        "prefill_seed": reply.tokens[0],
        "committed_ids": committed,
        "step_counts": steps,
    }, reply.decode_s


def main(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    rounds: Annotated[int, typer.Option(min=1)] = 5,
    json_out: Path | None = None,
):
    geometry.check_device(torch.device("cuda"))
    fixture = json.loads(FIXTURE.read_text())
    cases = fixture["cases"]
    assert set(cases) == {
        f"{kind}/{effort}" for kind in ("code", "prose") for effort in ("off", "high")
    }
    stops = set(fixture["stop_ids"])
    print(f"Loading {checkpoint} on {torch.cuda.get_device_name()}", flush=True)
    weights = ref.load_qwen4_weights(checkpoint)
    cache = ref.Qwen4Cache.empty(weights.config, PretokenizedModel.max_len, weights.embed.device)
    backends = {
        "plain": chat.Megakernel(weights, cache),
        "spec": chat.MegakernelSpec(weights, cache, mtp.load_mtp_weights(checkpoint, weights)),
    }
    output = provenance(
        {"benchmark": Path(__file__), "fixture": FIXTURE},
        {"checkpoint": str(checkpoint), "rounds": rounds},
    )
    output.update(warm_trajectories={}, rounds=[])
    failures = set()
    chats = {}
    for label, backend in backends.items():
        assert backend.capturable
        conversation = chats[label] = driver.Chat(PretokenizedModel(backend, stops))
        driver.prepare(conversation, driver.Sampling())
        warm = output["warm_trajectories"][label] = {}
        for name, case in cases.items():
            warm[name], _ = measure(conversation, case["prompt_ids"])
            if warm[name] != case[label]:
                failures.add(f"{label}/{name}: trajectory differs from {FIXTURE.name}")
        print(f"Warmed {label}; {len(failures)} trajectory mismatches so far", flush=True)

    for name in cases:
        warm = output["warm_trajectories"]
        if warm["plain"][name]["prefill_seed"] != warm["spec"][name]["prefill_seed"]:
            failures.add(f"{name}: plain and speculative prefill seeds differ")

    for r in range(rounds):
        summary = {label: {"seconds": 0.0, "commits": 0, "steps": 0} for label in chats}
        for i, (name, case) in enumerate(cases.items()):
            for label in reversed(chats) if (r + i) % 2 else chats:
                trace, seconds = measure(chats[label], case["prompt_ids"])
                if trace != output["warm_trajectories"][label][name]:
                    failures.add(f"{label}/{name}: nondeterministic in round {r + 1}")
                summary[label]["seconds"] += seconds
                summary[label]["commits"] += len(trace["committed_ids"])
                summary[label]["steps"] += len(trace["step_counts"])
        for row in summary.values():
            row["ms_per_commit"] = 1000 * row["seconds"] / row["commits"]
        output["rounds"].append(summary)
        print(f"Round {r + 1}: {summary}", flush=True)
    output["median_ms_per_commit"] = {
        label: statistics.median(row[label]["ms_per_commit"] for row in output["rounds"])
        for label in chats
    }
    output["failures"] = sorted(failures)
    if json_out is not None:
        json_out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Median ms/committed token: {output['median_ms_per_commit']}")
    if failures:
        raise ValueError("; ".join(sorted(failures)))


if __name__ == "__main__":
    typer.run(main)
