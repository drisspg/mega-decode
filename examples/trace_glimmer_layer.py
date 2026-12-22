"""Time or trace one synthetic B200 Glimmer verification layer at position 63.

Bench interleaves both unmarked graphs (input restore + layer, microseconds).
Run roles or waits under run-iket for exactly one marked launch, without a graph.
"""

import json
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

import typer

from mega_decode.command_line import check_arguments


def main(
    output_dir: Annotated[Path, typer.Option()],
    mode: Annotated[Literal["bench", "roles", "waits"], typer.Option()],
    variant: Annotated[Literal["row", "packed"] | None, typer.Option()] = None,
) -> None:
    if mode != "bench" and variant is None:
        raise typer.BadParameter("Select --variant for a marked launch")
    if mode == "bench" and variant is not None:
        raise typer.BadParameter("Bench always runs both variants")
    device = current_device()
    if not layer.b200_block(config(), target.T, device):
        raise RuntimeError("This example requires a B200-class GPU (SM100 or SM103, 148+ SMs)")
    with torch.cuda.stream(torch.cuda.Stream(device)):
        if mode == "bench":
            bench(output_dir, device)
        else:
            run_layer(variant, mode, output_dir / variant, device)


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import torch
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import layer, packing, ref
from mega_decode.glimmer import target_sm100 as target
from mega_decode.megakernel.bench_support import (
    Captured,
    benchmark_cuda_graph_stats,
    capture,
    graph_rounds,
    provenance,
)
from mega_decode.megakernel.constants import MMA_N, STRICT_CHECKS
from mega_decode.megakernel.device import current_device

CTAS = {"row": target.QKVG_CTAS, "packed": target.FULL_CTAS}
POS = 63
PROJECTIONS = ("q", "k", "v", "gate", "o", "gate_proj", "up_proj", "down_proj")


def config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        num_hidden_layers=1, layer_types=["sliding_attention"], layer_rope_theta=[500000]
    )


def make_op(variant: str, mode: str) -> layer.LayerKernel | target.TargetKernel:
    """Reconstruct the B200 Warpdrive plan offline, without initializing CUDA.

    ``get_or_build`` keys a kernel by its call, so these repeat ``layer.Layers``' calls.
    """
    cfg = config()
    norms = cfg.rms_norm_eps, cfg.post_norm_eps, cfg.qk_scale_factor
    if variant == "packed":
        op = target.TargetKernel.get_or_build(*norms, **STRICT_CHECKS)
    elif variant == "row":
        op = layer.LayerKernel.get_or_build(
            target.H,
            target.I,
            32,
            2,
            target.T // MMA_N,
            False,
            *norms,
            6,
            4,
            True,
            independent=False,
            **STRICT_CHECKS,
        )
    else:
        raise ValueError(variant)
    if mode == "bench":
        return op
    if mode not in ("roles", "waits"):
        raise ValueError(mode)
    return op.with_settings(trace_backend="iket", trace_waits=mode == "waits")


def rand(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16, device="cpu").uniform_(-0.02, 0.02)


def run_layer(variant: str, mode: str, folder: Path, device: torch.device) -> Captured | None:
    cfg = config()
    torch.manual_seed(718)

    # Pack on CPU so both variants see the same logical weights and no setup
    # transposes enter the capture.
    def projection(shape: tuple[int, int]) -> torch.Tensor:
        w = rand(*shape)
        return (packing.pack_projection(w) if variant == "packed" else w).to(device)

    weights = ref.Layer(
        *(rand(target.H).to(device) for _ in range(4)),
        **{
            name: projection(shape) for name, shape in zip(PROJECTIONS, target.SHAPES, strict=True)
        },
    )
    cache = ref.Cache.empty(cfg, 32768, device=device)
    for kv in (cache.k, cache.v):
        kv[0, :POS].copy_(rand(POS, cfg.num_key_value_heads, cfg.head_dim))
    x = rand(target.T, target.H).to(device)
    initial = x.clone()
    pos = torch.tensor([POS], device=device)
    stack = layer.Layers(cfg, [weights], cache, target.T)
    if stack.op is not make_op(variant, "bench") or stack.ctas != CTAS[variant]:
        raise RuntimeError(f"Unexpected {variant} layer dispatch")
    op = make_op(variant, mode)
    launch = layer.compile_layer(op, stack.gpu_arch)
    print(variant, mode, op.get_name(), stack.ctas, "CTAs")

    # Use Layers' launch arguments but supply distinct next-layer Q/K/V/gate
    # descriptors without executing a second layer under IKET.
    ((matrices, norms, keys, values, window, rope, tap),) = stack.layers
    if op.lookahead:
        following = tuple(projection(shape) for shape in target.SHAPES[: op.lookahead])
        matrices = matrices, following, 1
    taps = x.new_empty((target.T, 1, target.H))
    args = (
        matrices,
        norms,
        x,
        stack.scratch,
        keys,
        values,
        pos,
        stack.freq,
        stack.state,
        window,
        rope,
        taps,
        tap,
        stack.ctas,
    )
    outputs = (x, keys[: POS + target.T], values[: POS + target.T], *stack.scratch)
    gold = folder / "gold.pt"
    launch(*args)
    if mode == "bench":
        expected = [t.cpu() for t in outputs]
        for t in (x, keys[POS : POS + target.T], values[POS : POS + target.T], *stack.scratch):
            t.fill_(torch.nan)

        def step():
            x.copy_(initial)
            launch(*args)

        # The direct launch warmed this kernel. Do not overwrite the poison
        # before checking the first replay. Captured keeps the inputs alive.
        captured = capture(step, reps=1, device=device, warmup=0)
        captured.graph.replay()
    else:
        expected = torch.load(gold, weights_only=True)

    for i, (actual, reference) in enumerate(zip(outputs, expected, strict=True)):
        result = actual.cpu()
        if not torch.isfinite(result).all() or not torch.equal(
            result.view(torch.int16), reference.view(torch.int16)
        ):
            raise RuntimeError(f"Invalid or non-bitwise {variant} {mode} output {i}")
    if mode != "bench":
        print("BITWISE_OK", variant, mode)
        return None

    folder.mkdir(parents=True, exist_ok=True)
    torch.save(expected, gold)
    return captured


def bench(output_dir: Path, device: torch.device) -> None:
    """Time both variants' graphs in alternating rounds and record their provenance."""
    graphs = {}
    for name in CTAS:
        graph = run_layer(name, "bench", output_dir / name, device)
        assert graph is not None
        graphs[name] = graph
    rounds = {name: [] for name in graphs}
    for _, name, captured in graph_rounds(graphs, rounds=6):
        stats = benchmark_cuda_graph_stats(captured, num_iters=41, warmup_iters=5)
        rounds[name].append(stats.samples_us)
    for name, samples in rounds.items():
        (output_dir / name / "timings.json").write_text(json.dumps(samples))
        print("BENCH_OK", name, "restore + layer (us)", median(map(median, samples)))
    metadata = provenance(
        {"probe": Path(__file__), "row": Path(layer.__file__), "packed": Path(target.__file__)},
        {"position": POS, "tokens": target.T, "order": "alternating row/packed"},
        device=device,
    )
    (output_dir / "provenance.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
