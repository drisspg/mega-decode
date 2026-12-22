"""Compare trace_glimmer_layer.py captures offline. Requires the perfetto package."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments
from mega_decode.megakernel.constants import B200_SMS


def main(
    root: Path,
    capture: Annotated[
        bool, typer.Option(help="Capture on a B200-class GPU into a new ROOT before rendering.")
    ] = False,
    cta: Annotated[list[int] | None, typer.Option(min=0, max=B200_SMS - 1)] = None,
    min_wait_ns: Annotated[int, typer.Option(min=0)] = 128,
) -> None:
    """Use ROOT/{row,packed}/{timings.json,roles/,waits/}. Repeat --cta for detail tracks."""
    if capture:
        capture_layer(root)
    overview = TraceBuilder()
    for variant, size in CTAS.items():
        ctas = [c for c in (cta or [0, 1, 60, 64, 72, 80, 103, 104, 136]) if c < size]
        folder = root / variant
        rounds = json.loads((folder / "timings.json").read_text())
        print(f"{variant}: unmarked restore + layer {median(map(median, rounds)):.3f} µs")
        for mode in ("roles", "waits"):
            (raw,) = (folder / mode).glob("*.trace.json")
            op = make_op(variant, mode)
            schedule, epochs = predict(variant, trace_waits=op.trace_waits)
            names = {item.kind for item in schedule[0]}
            # Divergent polling can split the IKET range stack on warp zero.
            # Do not reconstruct its child intervals or count them as waits.
            ranges = read_grid(raw, op, size, exclude_warps=(0,))
            phases = [r for r in ranges if r.warp == 1 and r.name in names]
            detail = [r for r in ranges if show_detail(r, names, min_wait_ns)]
            if mode == "waits":
                check_channels(ranges, op, epochs)
            page = timeline_html(
                f"Glimmer · {variant} · {mode} · W1 phases",
                phases,
                detail,
                prediction=schedule,
                shared_tile="tile",
            )
            (folder / f"{mode}.html").write_text(page)
            if mode == "roles":
                (folder / "pipeline.html").write_text(op.describe(format="html"))
                add_phase_tracks(overview, variant, phases, ctas)
                print("W1 phase (all CTAs)   count   p50 µs   p95 µs   max µs")
                for name, s in summarize_by_tag(phases).items():
                    print(
                        f"{name:20} {s.count:6} {s.p50_ns / 1000:8.3f} {s.p95_ns / 1000:8.3f} {s.max_ns / 1000:8.3f}"
                    )
            else:
                representatives = [r for r in ranges if r.warp not in range(2, 8)]
                print("One warp per role; 'work' means outside marked waits, not utilization:")
                print(role_summary(representatives))
            path = folder / f"{mode}.pftrace"
            if not ctas:
                path.unlink(missing_ok=True)
                continue
            selected = [r for r in ranges if r.cta[0] in ctas]
            write_trace(
                path,
                recorded_roles(op, selected),
                selected,
                split_waits=mode == "waits",
                min_wait_ns=min_wait_ns,
            )
    overview.write(root / "phases.pftrace")
    print(f"Open {(root / 'packed/waits.html').resolve().as_uri()}")


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

from attn_gym.warpdrive import WarpSpecialized
from attn_gym.warpdrive.profiler import summarize_by_tag
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.ranges import Range, is_wait_operation
from attn_gym.warpdrive.trace_session import role_summary, write_trace

from examples.glimmer_schedule import predict
from examples.trace_glimmer_layer import CTAS, make_op
from mega_decode.megakernel.iket import add_phase_tracks, read_grid, recorded_roles, timeline_html


def check_channels(ranges: list[Range], op: WarpSpecialized, epochs: list[Counter[str]]) -> None:
    """Missing wait markers can shift all later epoch arrows on that CTA."""
    counts = Counter((r.cta[0], r.warp, r.name) for r in ranges)
    for name, channel in op._ws_chans.items():
        ((producer, _),) = channel.producers
        readers = [w for role, _ in channel.consumers for w in role.warps if w != 0]
        for c, expected in enumerate(epochs):
            sent = counts[c, producer.first_warp, name + ".acquire"]
            if sent != expected[name] or any(
                sent != counts[c, w, name + ".wait"] for w in readers
            ):
                raise ValueError(f"Missing or unmatched {name} epochs on CTA {c}")


def show_detail(item: Range, phases: set[str], min_wait_ns: int) -> bool:
    # The overview already shows warp 1's phases. Keep the other compute lanes.
    if item.name in phases:
        return item.warp != 1
    if item.name in ("tile", "warm") or item.name.startswith("prefetch."):
        return True
    return is_wait_operation(item.name) and item.duration_ns >= min_wait_ns


def capture_layer(root: Path) -> None:
    """Isolate the capture cache and run each IKET mode in its own process."""
    root.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        CUTE_DSL_NO_CACHE="1",
        WARPDRIVE_CACHE_DIR=str(root.resolve() / "cache"),
    )
    probe = [
        "timeout",
        "--foreground",
        "-k",
        "5s",
        "90s",
        sys.executable,
        "-m",
        "examples.trace_glimmer_layer",
        "--output-dir",
        str(root),
    ]
    subprocess.run([*probe, "--mode", "bench"], env=env, check=True)
    for variant in CTAS:
        for mode in ("roles", "waits"):
            runner = ["run-iket", "--output-dir", str(root / variant / mode)]
            cmd = [
                *runner,
                "profile",
                "--postprocess",
                "all",
                "--",
                *probe,
                "--variant",
                variant,
                "--mode",
                mode,
            ]
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    typer.run(main)
