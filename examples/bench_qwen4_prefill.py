"""Benchmark a warm default Qwen4 speculative prefill on one resident checkpoint.

Use the same UTF-8 corpus file, tokenizer, lengths and cache for both revisions. The
published corpus is 2701-0.txt from GITenberg/Moby-Dick--Or-the-Whale_2701 at
bdf1948e6cd00963730971e5624e764a35f238c3. Run once per revision per round with the
source selected by PYTHONPATH (and python -P), alternating revisions between rounds.
"""

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    corpus: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    json_out: Path,
    length: Annotated[
        list[int] | None, typer.Option(help="Prompt length; repeat to select sizes.")
    ] = None,
    validate: Annotated[
        bool,
        typer.Option(help="Compare <=8K logits to eager and generate from the longest prompt."),
    ] = False,
    samples: Annotated[int, typer.Option(min=1, help="Timed prefills per length.")] = 1,
    prepare: Annotated[
        bool, typer.Option(help="Warm the server before the requested sizes and compile order.")
    ] = True,
):
    if validate and not prepare:
        raise ValueError("continuation validation requires a prepared decode graph")
    lengths = length or LENGTHS
    if len(set(lengths)) != len(lengths):
        raise ValueError("specify each prompt length only once")
    device = current_device()
    options = chat.check_options(
        str(checkpoint), chat.DEFAULT_BACKEND, CAPACITY, 0.0, False, None, None, device=device
    )
    torch.cuda.reset_peak_memory_stats(device)
    model = chat.load_chat_model(checkpoint, options, device=device)
    conversation = driver.Chat(model)
    load_memory = {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    if prepare:
        driver.prepare(conversation, options.sampling)
    cases = prompts(model.tokenizer, corpus.read_text(encoding="utf-8-sig"), lengths)
    output = provenance(
        {"benchmark": Path(__file__), "chat": Path(chat.__file__)},
        {
            "checkpoint": checkpoint.name,
            "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
            "cache_capacity": CAPACITY,
            "backend": chat.DEFAULT_BACKEND,
            "samples_per_length": samples,
            "server_prepared": prepare,
        },
        device=model.device,
    )
    output["load_memory"] = load_memory
    print(
        f"{chat.__file__}: loaded {checkpoint.name} on {torch.cuda.get_device_name(device)}",
        flush=True,
    )
    rows = output["lengths"] = {}
    for n, ids in cases.items():
        conversation.restart()
        print(f"Warming {n} tokens", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        warm, count = conversation.prefill(ids)
        expected = warm.cpu()
        if count != n or not expected.isfinite().all():
            raise ValueError(f"invalid warm prefill at {n} tokens")
        warm_peak = torch.cuda.max_memory_allocated(device)
        warm_reserved = torch.cuda.max_memory_reserved(device)
        del warm
        allocated_before = torch.cuda.memory_allocated(device)
        times = []
        started_at = time.time()  # correlate with externally sampled GPU clocks/power
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(samples):
            conversation.restart()
            (logits, count), seconds = wall_seconds(device, conversation.prefill, ids)
            times.append(seconds)
            actual = logits.cpu()
            if count != n or not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
                raise ValueError(f"prefill did not repeat its warm FP32 logits at {n} tokens")
        seconds = statistics.median(times)
        row = rows[n] = {
            "started_at": started_at,
            "seconds": seconds,
            "sample_seconds": times,
            "tokens_per_s": n / seconds,
            "allocated_before_bytes": allocated_before,
            "warm_peak_allocated_bytes": warm_peak,
            "warm_peak_reserved_bytes": warm_reserved,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "ids_sha256": hashlib.sha256(
                torch.tensor(ids, dtype=torch.int32, device="cpu").numpy().tobytes()
            ).hexdigest(),
        }
        row["last_logits_sha256"] = hashlib.sha256(actual.numpy().tobytes()).hexdigest()
        row["seed_token"] = actual.argmax().item()
        if validate and n == max(lengths):
            row["greedy_continuation"] = continue_from_prefill(conversation, logits, n)
        if validate and n <= 8192:
            row["eager"] = compare_oracle(model.backend, ids, actual)
        print(f"{n}: {row}", flush=True)
        json_out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch
from transformers import PreTrainedTokenizerBase

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import provenance, wall_seconds
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import chat, ref

LENGTHS = [2048, 8192, 32768, 131072]
CAPACITY = 524288
NOTE = "\n\n[Editorial record: The proofreader for this extract was Mira Chen.]\n\n"
QUESTION = "According to the editorial record, who proofread this extract? Give only the name."


def prompts(
    tokenizer: PreTrainedTokenizerBase, text: str, lengths: list[int]
) -> dict[int, list[int]]:
    """Keep the rendered chat framing and exact lengths; put the diagnostic fact halfway in."""
    body = tokenizer.encode(text, add_special_tokens=False)
    note = tokenizer.encode(NOTE, add_special_tokens=False)
    marker = "<|endoftext|>"
    marker_id = tokenizer.convert_tokens_to_ids(marker)
    frame = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Read this manuscript extract.\n\n{marker}\n\n{QUESTION}"}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if frame.count(marker_id) != 1:
        raise ValueError("expected one insertion marker in the rendered chat")
    split = frame.index(marker_id)
    cases = {}
    for length in lengths:
        span = length - len(frame) + 1 - len(note)
        if not 0 <= span <= len(body) or length + 64 >= CAPACITY:
            raise ValueError(f"length {length} does not fit corpus, framing or cache")
        # Avoid front matter; different requests start in different parts of the book.
        start = (length + 3000) % (len(body) - span + 1)
        cut = start + span // 2
        cases[length] = (
            frame[:split] + body[start:cut] + note + body[cut : start + span] + frame[split + 1 :]
        )
        assert len(cases[length]) == length
    return cases


def compare_oracle(backend: chat.MegakernelSpec, ids: list[int], actual: torch.Tensor) -> dict:
    """Recompute last-token logits with the HF-ordered eager reference (2K chunks)."""
    # start=0 discards logical cache contents; no second 524K cache/checkpoint needed.
    tokens = torch.tensor(ids, device=backend.weights.embed.device)
    for start in range(0, len(ids), 2048):
        expected = ref.forward_tokens(
            backend.weights, tokens[start : start + 2048], start, backend.cache
        )
    expected = expected.cpu()
    if not expected.isfinite().all():
        raise ValueError("nonfinite last logits")
    got, want = actual.topk(10).indices.tolist(), expected.topk(10).indices.tolist()
    return {
        "max_abs": (actual - expected).abs().max().item(),
        "mean_abs": (actual - expected).abs().mean().item(),
        "oracle_logits_sha256": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
        "top1_match": actual.argmax().item() == expected.argmax().item(),
        "top10_overlap": len(set(got) & set(want)),
        "actual_top10_ids": got,
        "eager_top10_ids": want,
    }


def continue_from_prefill(conversation: driver.Chat, logits: torch.Tensor, length: int) -> str:
    """Greedily decode the existing caches; capturing a new graph here would overwrite them."""
    token = logits.argmax().reshape(1)
    conversation.pos.fill_(length - 1)
    rows = token.new_ones((1, 1 + conversation.tokens_per_step()))
    reply = [token.item()]
    stops = conversation.model.stops
    while len(reply) < 32 and not stops.intersection(reply):
        conversation.model.backend.reserve_steps(1)
        conversation.steps(token, rows, driver.GREEDY)
        count, *ids = rows[0].tolist()
        if not 1 <= count <= len(ids):
            raise ValueError(f"invalid speculative commit count {count}")
        reply.extend(ids[:count])
    end = next((i for i, t in enumerate(reply[:32]) if t in stops), 32)
    return conversation.model.tokenizer.decode(reply[:end], skip_special_tokens=True)


if __name__ == "__main__":
    typer.run(main)
