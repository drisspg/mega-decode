"""Compare trace_glimmer_layer.py captures offline. Requires the perfetto package."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Annotated

import typer
from attn_gym.warpdrive.profiler import summarize_by_tag
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.ranges import Range
from attn_gym.warpdrive.trace_session import role_summary, write_trace

from examples.trace_glimmer_layer import make_op
from mega_decode.glimmer.target_sm100 import CTAS
from mega_decode.megakernel.iket import add_phase_tracks, read_grid

PHASES = (
    "input.norm",
    "qkv.gate",
    "qkv.prepare",
    "attention",
    "out.proj",
    "residual.norm",
    "mlp.gate_up",
    "mlp.down",
    "residual.out",
)


def compute_phases(ranges: list[Range], variant: str) -> list[Range]:
    """Keep all CTAs, including those with no tile in a given phase."""
    sync, count = ("grid.sync", 8) if variant == "row" else ("handoff", 6)
    by_cta = defaultdict(list)
    for item in ranges:
        if item.warp == 1 and (item.name in PHASES or item.name == sync):
            by_cta[item.cta[0]].append(item)
    phases = []
    for i in range(CTAS):
        track = sorted(by_cta[i], key=lambda r: (r.start_ns, r.end_ns))
        if (
            tuple(r.name for r in track if r.name != sync) != PHASES
            or len(track) != len(PHASES) + count
            or any(a.end_ns > b.start_ns for a, b in pairwise(track))
        ):
            raise ValueError(f"Incomplete or overlapping {variant} phases on CTA {i}")
        phases.extend(track)
    return phases


def check_channels(ranges: list[Range], variant: str) -> None:
    """Missing wait markers can shift all later epoch arrows on that CTA."""
    counts = Counter((r.cta[0], r.warp, r.name) for r in ranges)
    compute = range(1, 8)
    channels = (
        [("w", 8, compute)]
        if variant == "row"
        else [("w", 8, (10,)), ("b", 9, (10,)), ("acc", 10, compute)]
    )
    for name, producer, readers in channels:
        for i in range(CTAS):
            sent = counts[i, producer, name + ".acquire"]
            if not sent or any(sent != counts[i, w, name + ".wait"] for w in readers):
                raise ValueError(f"Missing or unmatched {name} epochs on CTA {i}")


def main(
    root: Path,
    cta: Annotated[list[int] | None, typer.Option(min=0, max=CTAS - 1)] = None,
    min_wait_ns: Annotated[int, typer.Option(min=0)] = 128,
) -> None:
    """Use ROOT/{row,packed}/{timings.json,roles/,waits/}. Repeat --cta for detail tracks."""
    ctas = cta or [0, 1, 64, 72, 80, 103, 104, 135]
    overview = TraceBuilder()
    for variant in ("row", "packed"):
        folder = root / variant
        rounds = json.loads((folder / "timings.json").read_text())
        print(f"{variant}: unmarked restore + layer {median(map(median, rounds)):.3f} µs")
        for mode in ("roles", "waits"):
            (raw,) = (folder / mode).glob("*.trace.json")
            op = make_op(variant, mode)
            # Divergent polling can split the IKET range stack on warp zero.
            # Do not reconstruct its child intervals or count them as waits.
            ranges = read_grid(raw, op, CTAS, exclude_warps=(0,))
            if mode == "roles":
                phases = compute_phases(ranges, variant)
                add_phase_tracks(overview, variant, phases, ctas)
                print("W1 phase (all CTAs)   count   p50 µs   p95 µs   max µs")
                for name, s in summarize_by_tag(phases).items():
                    print(
                        f"{name:20} {s.count:6} {s.p50_ns / 1000:8.3f} {s.p95_ns / 1000:8.3f} {s.max_ns / 1000:8.3f}"
                    )
            else:
                check_channels(ranges, variant)
                print("Marked waits, one warp per role (not additive):")
                print(role_summary([r for r in ranges if r.warp not in range(2, 8)]))
            selected = [r for r in ranges if r.cta[0] in ctas]
            write_trace(
                folder / f"{mode}.pftrace",
                op,
                selected,
                split_waits=mode == "waits",
                min_wait_ns=min_wait_ns,
            )
    overview.write(root / "phases.pftrace")


if __name__ == "__main__":
    typer.run(main)
