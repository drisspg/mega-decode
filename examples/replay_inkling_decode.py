"""Replay Inkling's GB200 checkpoint fixtures: target states and complete greedy replies."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)]):
    """Check the pinned Inkling-2-Mini checkpoint on one GB200 (no adapter)."""
    device = current_device()
    gpu = torch.cuda.get_device_properties(device)
    if "GB200" not in gpu.name or gpu.multi_processor_count != 152:
        raise ValueError(f"The fixtures were recorded on a 152-SM GB200, not {gpu.name}")
    fixture = json.loads(FIXTURE.read_text())
    check_forwards(checkpoint, fixture, device)
    for width in (4, 8):
        check_replies(checkpoint, fixture["trajectories"], width, device)


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

from mega_decode.inkling import chat, quant, ref
from mega_decode.inkling.megakernel import InklingDecoder
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.bench_support import capture, digest
from mega_decode.megakernel.device import current_device

FIXTURE = Path(__file__).with_name("inkling_decode_gb200.json")
CACHE_FIELDS = ("k", "v", "conv_k", "conv_v", "conv_attn", "conv_mlp")


def check_forward(decoder: InklingDecoder, cache: ref.InklingCache, expected: dict) -> None:
    """Restore the same prefix and replay A, B, A without resetting launch epochs."""
    pos = expected["position"]
    ids = torch.tensor(expected["ids"], device=cache.k.device)
    width = ids.numel()
    block = width > 1
    call = decoder.decode_block if block else decoder
    states = (decoder.block_runners if block else decoder.token_runners).states
    position = torch.tensor([pos], dtype=torch.int32, device=ids.device)
    driver.compile_kernels(decoder.kernels(block=block))
    saved = {name: getattr(cache, name).clone() for name in CACHE_FIELDS}
    if {name: digest(t) for name, t in saved.items()} != expected["prefill"]:
        raise ValueError(f"Prefill cache mismatch at position {pos}, width {width}")
    graph = capture(lambda: call(ids, position, cache), reps=1, device=ids.device)
    for index in (0, 1, 0):
        for name, value in saved.items():
            getattr(cache, name).copy_(value)
        ids.copy_(ids.new_tensor(expected["alternate_ids" if index else "ids"]))
        graph.output.fill_(float("nan"))
        states.fill_(float("nan"))
        for kv in (cache.k, cache.v):
            kv[:, :, pos : pos + width].fill_(float("nan"))
        graph.graph.replay()
        observed = {name: digest(getattr(cache, name)) for name in CACHE_FIELDS}
        observed.update(logits=digest(graph.output), states=digest(states))
        if observed != expected["replays"][index]:
            mismatches = [k for k, sha in observed.items() if sha != expected["replays"][index][k]]
            raise ValueError(f"Position {pos}, width {width}, input {index}: {mismatches}")
    for name, value in saved.items():
        getattr(cache, name).copy_(value)


def check_forwards(checkpoint: Path, fixture: dict, device: torch.device) -> None:
    weights = quant.load_quantized_inkling_weights(checkpoint, device=device)
    cases = fixture["forwards"]
    for width in (1, 4, 8):
        cache = ref.InklingCache.empty(weights.config, 2048, device=device)
        prompt = torch.tensor(fixture["oracle_prompt_ids"], device=device)
        anchor = quant.forward_tokens(weights, prompt, 0, cache).argmax().item()
        case = cases[f"bench_t{width}"]
        if anchor != case["ids"][0]:
            raise ValueError(f"Oracle prefill seed mismatch at width {width}")
        decoder = InklingDecoder(weights, block_tokens=width if width > 1 else None)
        check_forward(decoder, cache, case)
        if width > 1:
            cache = ref.InklingCache.empty(weights.config, 2048, device=device)
            backend = chat.MegakernelSpec(weights, cache, checkpoint, width)
            driver.compile_kernels(backend.kernels())
            ids = fixture["verify_prompt_ids"]
            anchor = backend.prefill(ids, 0).argmax().reshape(1)
            drafts = backend.drafter.propose(anchor, anchor.new_tensor([len(ids)]))
            if torch.cat((anchor, drafts)).tolist() != cases[f"chat_t{width}"]["ids"]:
                raise ValueError(f"Verify prefill seed or draft mismatch at width {width}")
            for n in (1, 4) if width == 4 else (8,):
                check_forward(backend.target.decoder, cache, cases[f"chat_t{n}"])
        print(f"Matched T{width} forward hashes", flush=True)


def check_replies(checkpoint: Path, cases: list[dict], width: int, device: torch.device) -> None:
    options = driver.ChatOptions(
        backend="megakernel-spec", max_len=32768, verify_tokens=width, reasoning_effort="low"
    )
    session = driver.load_chat(chat, str(checkpoint), options, device=device)
    session.model.stops.clear()  # The fixture ignores EOS for fixed 256-token replies.
    replay, token, rows = session.decoder(options.sampling)
    counts: list[torch.Tensor] = []

    def observe(start: int) -> None:
        replay(start)
        counts.append(rows[:, 0].clone())

    session.graphs[options.sampling] = observe, token, rows
    if len(cases) != 8:
        raise ValueError("Expected all eight greedy requests")
    for i, case in enumerate(cases):
        session.restart()
        counts.clear()
        expected = case[f"t{width}"]
        reply = session.generate(case["prompt_ids"], 256, options.sampling, lambda *_: None)
        if (
            reply.tokens != expected["tokens"]
            or torch.cat(counts).tolist() != expected["step_counts"]
        ):
            raise ValueError(f"Request {i}, verify width {width}: reply or commit counts changed")
    print(f"Matched all T{width} greedy replies and step counts", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        typer.run(main)
