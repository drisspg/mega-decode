"""Replay four 64-token Qwen4 continuations from each backend's production prefill.

One checkpoint, two live greedy CUDA graphs, fresh logical conversations and a 512-token cache.
Time Chat.generate's decode loop, including its readback; exclude the prefill seed and
count every committed token on the final replay (also those clipped from the response).
BF16 must match the published fixture; FP8 may generate different tokens. Both must
repeat their exact warm trajectories (seed, committed IDs and step widths) every round.
"""

import json
import statistics
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    rounds: Annotated[int, typer.Option(min=1)] = 5,
    json_out: Path | None = None,
):
    device = current_device()
    geometry.check_device(device)
    fixture = load_fixture()
    cases = fixture["cases"]
    stops = set(fixture["stop_ids"])
    print(f"Loading {checkpoint} on {torch.cuda.get_device_name(device)}", flush=True)
    weights = ref.load_qwen4_weights(checkpoint, device=device)
    cache = ref.Qwen4Cache.empty(
        weights.config, PretokenizedModel.max_len, device=weights.embed.device
    )
    backends = {
        "plain": chat.Megakernel(weights, cache),
        "spec": chat.MegakernelSpec(weights, cache, mtp.load_mtp_weights(checkpoint, weights)),
    }
    output = provenance(
        {"benchmark": Path(__file__), "fixture": FIXTURE, "config": checkpoint / "config.json"},
        {
            "checkpoint": str(checkpoint.resolve()),
            "rounds": rounds,
            "temperature": driver.GREEDY.temperature,
        },
        device=weights.embed.device,
    )
    fp8 = weights.fp8
    output.update(
        precision="fp8" if fp8 else "bf16",
        trajectory_gate="warm replay" if fp8 else "BF16 fixture and warm replay",
        warm_trajectories={},
        prefill_top2={},
        rounds=[],
    )
    failures = set()
    chats = {}
    for label, backend in backends.items():
        assert backend.capturable
        conversation = chats[label] = driver.Chat(PretokenizedModel(backend, stops))
        driver.prepare(conversation, driver.GREEDY)
        warm = output["warm_trajectories"][label] = {}
        seeds = output["prefill_top2"][label] = {}
        for name, case in cases.items():
            warm[name], _ = measure(conversation, case["prompt_ids"], f"{label}/{name}")
            # Record the seed margin outside the timer: T=1 and block replay round differently.
            conversation.restart()
            logits, _ = conversation.prefill(case["prompt_ids"])
            values, ids = logits.topk(2)
            seeds[name] = {"ids": ids.tolist(), "logits": values.tolist()}
            if logits.argmax().item() != warm[name]["prefill_seed"]:
                failures.add(f"{label}/{name}: standalone prefill seed changed")
            if not fp8 and warm[name] != case[label]:
                failures.add(f"{label}/{name}: trajectory differs from {FIXTURE.name}")
        print(f"Warmed {label}; {len(failures)} trajectory mismatches so far", flush=True)

    warm = output["warm_trajectories"]
    output["prefill_seed_mismatches"] = [
        name
        for name in cases
        if warm["plain"][name]["prefill_seed"] != warm["spec"][name]["prefill_seed"]
    ]
    if not fp8:
        failures.update(
            f"{name}: plain and speculative prefill seeds differ"
            for name in output["prefill_seed_mismatches"]
        )

    for r in range(rounds):
        summary = {label: {"seconds": 0.0, "commits": 0, "steps": 0} for label in chats}
        for i, (name, case) in enumerate(cases.items()):
            for label in reversed(chats) if (r + i) % 2 else chats:
                trace, seconds = measure(chats[label], case["prompt_ids"], f"{label}/{name}")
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
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import chat, geometry, mtp, ref

FIXTURE = Path(__file__).with_name("qwen4_trajectories.json")


@dataclass
class PretokenizedModel(chat.Qwen4ChatModel):
    """Use production prefill and warm-up with shared weights and pre-rendered IDs."""

    backend: chat.Megakernel | chat.MegakernelSpec
    stops: set[int]
    max_len: int = 512

    @property
    def device(self) -> torch.device:
        return self.backend.weights.embed.device


def load_fixture() -> dict:
    fixture = json.loads(FIXTURE.read_text())
    if set(fixture["cases"]) != {
        f"{kind}/{effort}" for kind in ("code", "prose") for effort in ("off", "high")
    }:
        raise ValueError(f"expected four rendered prompts in {FIXTURE}")
    return fixture


def measure(conversation: driver.Chat, ids: list[int], name: str) -> tuple[dict, float]:
    ends = []
    conversation.restart()
    reply = conversation.generate(
        ids, 64, driver.GREEDY, lambda tokens, elapsed: ends.append(len(tokens))
    )
    if reply.stopped or len(reply.tokens) != 64 or reply.prompt_tokens != len(ids):
        raise ValueError(
            f"{name}: expected a fresh non-stopping 64-token continuation; "
            f"got {len(reply.tokens)} tokens, stopped={reply.stopped}, "
            f"prefilled={reply.prompt_tokens}/{len(ids)}"
        )

    # No instrumentation inside the graph. The callbacks count visible IDs including the
    # prefill seed. Only the final replay can overrun; its complete rows still live on device.
    rows = conversation.decoder(driver.GREEDY)[2].tolist()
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
    if conversation.model.stops.intersection(committed):
        raise ValueError(f"{name}: unexpected stop token in the last replay's clipped tail")
    return {
        "prefill_seed": reply.tokens[0],
        "committed_ids": committed,
        "step_counts": steps,
    }, reply.decode_s


if __name__ == "__main__":
    typer.run(main)
