"""Regenerate the GB200 greedy-loop fixture and teacher-force its final tokens on a fresh cache.

Run the command in qwen4_greedy_loop.json with the pinned checkpoint cached locally.
The oracle checks the verifier's *actual* prefix, not a second free-running trajectory.
"""

import json
from itertools import takewhile
from pathlib import Path
from statistics import median

import typer

from mega_decode.command_line import check_arguments


def main(output: Path) -> None:
    """Write the regenerated observation to OUTPUT and compare with the recorded run."""
    driver.quiet_libraries()
    fixture = json.loads(FIXTURE.read_text())
    request = fixture["request"]
    device = current_device()
    if "GB200" not in torch.cuda.get_device_name(device):
        raise ValueError("Use a GB200 for comparison to this recorded greedy trajectory")
    checkpoint = ref.checkpoint_dir(request["model"], revision=request["checkpoint_revision"])
    greedy = driver.Sampling(temperature=request["temperature"])
    options = driver.ChatOptions(
        backend=request["backend"],
        max_len=request["max_len"],
        sampling=greedy,
        thinking=request["thinking"],
        verify_tokens=request["verify_tokens"],
    )
    model = chat.Qwen4ChatModel(checkpoint, options, device=device)
    conversation = driver.Chat(model)
    driver.compile_kernels(model.backend.kernels())
    prompt_ids = model.prompt_ids([{"role": "user", "content": request["prompt"]}])
    reply = conversation.generate(
        prompt_ids, request["max_new_tokens"], greedy, lambda ids, _: tail_period(ids) is None
    )
    period = tail_period(reply.tokens)
    if period is None:
        raise ValueError("No greedy loop detected")
    rows = reference_tail(
        model.backend.weights, prompt_ids + reply.tokens, options.max_len, period
    )
    run_length = sum(1 for _ in takewhile(lambda t: t == reply.tokens[-1], reversed(reply.tokens)))
    observation = {
        "prompt_ids": prompt_ids,
        "generated_ids": reply.tokens,
        "tail_period": period,
        "final_token_run_length": run_length,
        "reference": rows,
    }
    output.write_text(json.dumps(observation) + "\n")
    if observation != fixture["observation"]:
        raise ValueError(
            f"Observation differs from {FIXTURE.name}; compare the raw rows in {output}"
        )
    margins = [row["margin"] for row in rows]
    print(
        f"Matched {len(reply.tokens)} generated tokens; last {run_length} are ID "
        f"{reply.tokens[-1]}. {len(rows)} oracle margins: {min(margins)}–{max(margins)} "
        f"(median {median(margins)})."
    )


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import chat, ref

FIXTURE = Path(__file__).with_name("qwen4_greedy_loop.json")


def tail_period(tokens: list[int]) -> int | None:
    """Original stopping rule, checked after each speculative commit batch."""
    for period in range(1, 33):
        window = max(100, 8 * period)
        if len(tokens) >= window and tokens[-window:-period] == tokens[-window + period :]:
            return period
    return None


def reference_tail(
    weights: ref.Qwen4Weights, tokens: list[int], max_len: int, period: int
) -> list[dict]:
    first = len(tokens) - max(16, 3 * period)
    cache = ref.Qwen4Cache.empty(weights.config, max_len, device=weights.embed.device)
    ids = torch.tensor(tokens, device=weights.embed.device)
    # Feed through first - 2. Each subsequent single-token call predicts the ID at pos.
    for start in range(0, first - 1, 128):
        ref.forward_tokens(weights, ids[start : min(start + 128, first - 1)], start, cache)
    rows = []
    for pos in range(first, len(tokens)):
        logits = ref.forward_tokens(weights, ids[pos - 1 : pos], pos - 1, cache)
        values, indices = logits.topk(2)
        rows.append(
            {
                "position": pos,
                "generated_id": tokens[pos],
                "top2_ids": indices.tolist(),
                "top2_logits": values.tolist(),
                "margin": (values[0] - values[1]).item(),
            }
        )
    return rows


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
