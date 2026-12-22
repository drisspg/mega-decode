"""Compare batch-one Qwen4 torch, staged, fused-half and full-visit decode on one checkpoint.

    python -m mega_decode.qwen4.bench --json-out qwen4.json

Context includes the token being decoded. Each CUDA graph repeatedly rewrites only that
position: fixed input pointers, identical prefix state and actual routing. Timings cover
whole graph replays, without per-kernel Python dispatch, sampling, or prefill. Weights may
stream from DRAM; no cache flush or clock lock is requested. The BF16 checkpoint's modeled
minimum traffic is 6.80/6.82 GB per token at 1K/8K respectively (about 0.85 ms at the
GB200's nominal 8 TB/s, not a timing).
"""

import json
import math
import statistics
import time
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(
    checkpoint: str = "Qwen/Qwen4-35B-A3B",
    context: Annotated[
        list[int] | None,
        typer.Option(help="tokens including this step; repeatable (default 1024,8192)"),
    ] = None,
    capacity: Annotated[
        int | None,
        typer.Option(
            help="KV cache capacity in tokens (default: each context rounded to a group)"
        ),
    ] = None,
    rounds: Annotated[int, typer.Option(min=1, help="interleaved rotating rounds (odd)")] = 5,
    iters: Annotated[int, typer.Option(min=1, help="timed replays per round per backend")] = 20,
    schedule: Annotated[
        list[str] | None,
        typer.Option(
            help="Repeat to compare schedules: staged, visit, megakernel (the BF16 default set; "
            "SM100 FP8 omits staged), halves (the default megakernel schedule "
            "by name), or gdn-{halves,visit}/indexed-{staged,mlp,halves,visit} for two "
            "different modes."
        ),
    ] = None,
    json_out: Path | None = None,
    timeline: Annotated[
        bool, typer.Option(help="Include ordered CUDA node durations and signed gaps (non-torch).")
    ] = False,
):
    contexts = context or [1024, 8192]
    if not rounds % 2 or min(contexts) < 2:
        raise typer.BadParameter("rounds must be odd; contexts must have at least two tokens")
    try:
        cache_capacity(max(contexts), ref.Qwen4Config.index_group, capacity)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    weights = ref.load_qwen4_weights(checkpoint, device=current_device())
    device = weights.embed.device
    rng = torch.Generator(device=device).manual_seed(0)
    prompt = torch.randint(
        weights.config.vocab_size, (max(contexts) - 1,), generator=rng, device=device
    )
    output = provenance(
        {p.stem: p for p in Path(__file__).parent.glob("*.py")},
        {
            "checkpoint": checkpoint,
            "contexts": contexts,
            "capacity": capacity,
            "rounds": rounds,
            "schedules": schedule,
            "timeline": timeline,
            "iters": iters,
            "seed": 0,
        },
        device=device,
    )
    output["results"] = []
    for length in contexts:
        row = benchmark_context(
            weights,
            prompt[: length - 1],
            rounds,
            iters,
            schedule,
            capacity=capacity,
            timeline=timeline,
        )
        print(json.dumps(row), flush=True)
        output["results"].append(row)
    if json_out is not None:
        json_out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch

from mega_decode.megakernel.bench_support import (
    Captured,
    benchmark_cuda_graph_stats,
    capture,
    provenance,
    replay_timed,
    settle,
)
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import fast, fp8_experts, geometry, prefill, ref
from mega_decode.qwen4.runner import Qwen4Megakernel


def graph_nodes(captured: Captured) -> list[dict]:
    """One replay's ordered CUPTI nodes, in microseconds relative to its first CUDA node.

    Keep signed gaps: overlapping kernels can start before the preceding kernel finishes.
    This trace is collected *after* the uninstrumented benchmark.
    """
    # The profiler synchronizes the current device on exit.
    with (
        torch.cuda.device(captured.device),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof,
    ):
        captured.graph.replay()
        torch.cuda.synchronize(captured.device)
    nodes = sorted(
        (e.time_range.start, e.time_range.end, e.name)
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0
    )
    if not nodes:
        raise RuntimeError("CUPTI returned no CUDA nodes for the captured step")
    start = previous_end = nodes[0][0]
    records = []
    for a, b, name in nodes:
        records.append(
            {
                "kernel": name,
                "start_us": a - start,
                "duration_us": b - a,
                "gap_us": a - previous_end,
            }
        )
        previous_end = b
    return records


def cache_capacity(context: int, group: int, capacity: int | None) -> int:
    if capacity is None:
        capacity = math.ceil(context / group) * group
    if capacity < context:
        raise ValueError(f"capacity {capacity} is smaller than context {context}")
    geometry.check_capacity(capacity, group)
    return capacity


@torch.no_grad()
def benchmark_context(
    weights: ref.Qwen4Weights,
    prompt: torch.Tensor,
    rounds: int,
    iters: int,
    schedules: list[str] | None = None,
    *,
    capacity: int | None = None,
    timeline: bool = False,
) -> dict:
    c = weights.config
    context = prompt.numel() + 1
    capacity = cache_capacity(context, c.index_group, capacity)
    baseline = ref.Qwen4Cache.empty(c, capacity, device=prompt.device)
    first = prefill.prefill_prompt(weights, baseline, prompt.tolist(), 0)
    token = first.argmax().reshape(1)
    pos = torch.tensor([prompt.numel()], dtype=torch.int32, device=prompt.device)
    modes = {"staged": "staged", "halves": "halves", "visit": "visit", "megakernel": None}
    for linear in ("halves", "visit"):
        for indexed in ("staged", "mlp", "halves", "visit"):
            if linear != indexed:
                modes[f"gdn-{linear}/indexed-{indexed}"] = tuple(
                    linear if kind == ref.LINEAR else indexed for kind in c.layer_types
                )
    w8a8 = weights.fp8 and geometry.streams_fp8(prompt.device)
    labels = schedules or (["visit", "megakernel"] if w8a8 else ["staged", "visit", "megakernel"])
    if missing := set(labels) - modes.keys():
        raise ValueError(f"unknown schedules {sorted(missing)}; choose from {sorted(modes)}")
    runners = {
        name: Qwen4Megakernel(
            weights,
            ref.Qwen4Cache(**{k: v.clone() for k, v in vars(baseline).items()}),
            layer_mode=modes[name],
        )
        for name in labels
    }
    eager = partial(fast.decode_step, weights, token, pos, baseline)
    torch_logits = eager()
    # The capturable torch backend uses BF16 activations. Compare W8A8 against its own
    # mathematical oracle outside capture: active-expert selection synchronizes to the host.
    expected = (
        ref.forward_tokens(weights, token, pos, baseline, kernels=fp8_experts.KERNELS)
        if w8a8
        else torch_logits
    )
    torch_label = "torch_w8a16" if w8a8 else "torch"
    graphs = {torch_label: capture(eager, 1, device=token.device)}
    compile_s, parity = {}, {}
    for label, runner in runners.items():
        start = time.perf_counter()
        for fn, *args in runner.kernels():
            fn(*args)
        compile_s[label] = time.perf_counter() - start
        step = partial(runner.step, token, pos)
        actual = step().clone()
        # Fail on a non-finite result or a top-1 mismatch outside this step's error bound.
        diff = actual - expected
        max_error = diff.abs().max().item()
        prediction = actual.argmax().item()
        gap = (expected.max() - expected[prediction]).item()
        if not math.isfinite(max_error) or gap > max_error:
            raise RuntimeError(
                f"context {context}: {label} prediction {prediction}, "
                f"oracle gap {gap}, max error {max_error}, oracle top two {expected.topk(2)}"
            )
        parity[label] = {
            "prediction": prediction,
            "oracle_gap": gap,
            "max_logit_error": max_error,
            "rms_logit_error": diff.square().mean().sqrt().item(),
        }
        graphs[label] = capture(step, 1, device=token.device)
        runner.logits.fill_(float("nan"))
        graphs[label].graph.replay()
        torch.testing.assert_close(runner.logits, actual, rtol=0, atol=0)
    settle(graphs.values(), 1.0)
    round_ms = {name: [] for name in graphs}
    names = list(graphs)
    for r in range(rounds):
        start = r % len(names)
        for name in names[start:] + names[:start]:
            stats = benchmark_cuda_graph_stats(graphs[name], num_iters=iters, warmup_iters=5)
            round_ms[name].append(stats.median_us / 1_000)
    launches, timelines = {}, {}
    for name, graph in graphs.items():
        if timeline and name != torch_label:
            timelines[name] = graph_nodes(graph)
            launches[name] = len(timelines[name])
        else:
            _, events = replay_timed(graph, reps=1, warmup=0)
            launches[name] = sum(len(samples) for samples in events.values())
    return {
        **({"node_timelines": timelines} if timeline else {}),
        "context": context,
        "capacity": capacity,
        "token": token.item(),
        "torch_prediction": torch_logits.argmax().item(),
        "parity_oracle": "torch_w8a8" if w8a8 else "torch",
        "oracle_prediction": expected.argmax().item(),
        "parity": parity,
        "compile_or_cache_load_s": compile_s,
        "launches_per_step": launches,
        "round_medians_ms_per_token": round_ms,
        "median_ms_per_token": {
            name: statistics.median(times) for name, times in round_ms.items()
        },
    }


if __name__ == "__main__":
    typer.run(main)
