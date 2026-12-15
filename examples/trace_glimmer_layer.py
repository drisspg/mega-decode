"""Time or trace one synthetic B200 Glimmer verification layer at position 63.

Run bench first in a separate output directory for each variant. It saves the
unmarked outputs and graph timings (input restore + layer, microseconds). Then
run roles or waits under run-iket for exactly one marked launch, without a graph.
"""

import json
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

import torch
import typer
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import layer, packing, ref
from mega_decode.glimmer import target_sm100 as target
from mega_decode.megakernel.bench_support import benchmark_cuda_graph_stats, settle
from mega_decode.megakernel.constants import MMA_N

POS = 63
PROJECTIONS = ("q", "k", "v", "gate", "o", "gate_proj", "up_proj", "down_proj")


def config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        num_hidden_layers=1, layer_types=["sliding_attention"], layer_rope_theta=[500000]
    )


def make_op(variant: str, mode: str) -> layer.LayerKernel | target.TargetKernel:
    """Reconstruct the B200 Warpdrive plan offline, without initializing CUDA."""
    cfg = config()
    norms = cfg.rms_norm_eps, cfg.post_norm_eps, cfg.qk_scale_factor
    if variant == "packed":
        op = target.TargetKernel.get_or_build(*norms, alias_check="strict")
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
            alias_check="strict",
        )
    else:
        raise ValueError(variant)
    if mode == "bench":
        return op
    if mode not in ("roles", "waits"):
        raise ValueError(mode)
    return op.with_settings(trace_backend="iket", trace_waits=mode == "waits")


def rand(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16).uniform_(-0.02, 0.02)


@torch.no_grad()
def main(
    variant: Annotated[Literal["row", "packed"], typer.Option()],
    mode: Annotated[Literal["bench", "roles", "waits"], typer.Option()],
    output_dir: Path = Path("."),
) -> None:
    cfg = config()
    if not layer.b200_block(cfg, target.T, "cuda"):
        raise RuntimeError("This example requires a 148-SM B200")
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(718)

    # Pack on CPU so both variants see the same logical weights and no setup
    # transposes enter the capture.
    def projection(shape: tuple[int, int]) -> torch.Tensor:
        w = rand(*shape)
        return (packing.pack_projection(w) if variant == "packed" else w).cuda()

    weights = ref.Layer(
        *(rand(target.H).cuda() for _ in range(4)),
        **{
            name: projection(shape) for name, shape in zip(PROJECTIONS, target.SHAPES, strict=True)
        },
    )
    cache = ref.Cache.empty(cfg, 32768)
    for kv in (cache.k, cache.v):
        kv[0, :POS].copy_(rand(POS, cfg.num_key_value_heads, cfg.head_dim))
    x = rand(target.T, target.H).cuda()
    initial = x.clone()
    pos = torch.tensor([POS], device="cuda")
    stack = layer.Layers(cfg, [weights], cache, target.T)
    assert stack.op is make_op(variant, "bench") and stack.ctas == target.CTAS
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
    gold = output_dir / "gold.pt"
    launch(*args)
    if mode == "bench":
        expected = [t.cpu() for t in outputs]
        for t in (x, keys[POS : POS + target.T], values[POS : POS + target.T], *stack.scratch):
            t.fill_(torch.nan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            x.copy_(initial)
            launch(*args)
        graph.replay()
    else:
        expected = torch.load(gold, weights_only=True)

    for i, (actual, reference) in enumerate(zip(outputs, expected, strict=True)):
        result = actual.cpu()
        assert torch.isfinite(result).all(), i
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16)), i
    if mode != "bench":
        print("BITWISE_OK", variant, mode)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(expected, gold)
    settle([graph], 1.0)
    rounds = [
        benchmark_cuda_graph_stats(graph, num_iters=41, warmup_iters=5).samples_us
        for _ in range(5)
    ]
    (output_dir / "timings.json").write_text(json.dumps(rounds))
    print("BENCH_OK", variant, "restore + layer (us)", median(map(median, rounds)))


if __name__ == "__main__":
    typer.run(main)
