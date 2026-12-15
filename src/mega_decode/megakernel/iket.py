"""Offline IKET views for a one-dimensional grid of persistent Warpdrive CTAs."""

from collections import Counter, defaultdict
from pathlib import Path

from attn_gym.warpdrive import WarpSpecialized, plan_from_warpdrive
from attn_gym.warpdrive.profiler import parse_iket
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.pipeline import join
from attn_gym.warpdrive.profiler.ranges import Range


def read_grid(
    path: Path, op: WarpSpecialized, ctas: int, *, exclude_warps: tuple[int, ...] = ()
) -> list[Range]:
    """Check one full role body per warp and CTA before selecting a smaller view.

    The plan describes the enclosing roles, not a uniform rate for the rings
    inside them. Resolve the cluster rank from the kernel, not IKET metadata.
    """
    grid = defaultdict(list)
    for item in parse_iket(path):
        if item.warp not in exclude_warps:
            grid[item.cta].append(item)
    if grid.keys() != {(i, 0, 0) for i in range(ctas)}:
        raise ValueError(f"Expected one 1D grid of {ctas} CTAs in {path}")
    plans = [plan_from_warpdrive(op, cta=i).schedule(1) for i in range(op.cluster.size)]
    for cta, local in grid.items():
        plan = plans[cta[0] % len(plans)]
        measured = join(local, plan, cta=cta)
        counts = {
            role.name: len(set(range(role.warp_start, role.warp_end)).difference(exclude_warps))
            for role in plan.roles
        }
        for region in measured.regions:
            if region.sample_count != counts[region.role]:
                raise ValueError(f"Incomplete {region.name} warp coverage on CTA {cta}")
    return [item for local in grid.values() for item in local]


def add_phase_tracks(
    trace: TraceBuilder, label: str, phases: list[Range], ctas: list[int]
) -> None:
    """Align each launch to its first phase. Supply disjoint ranges on one warp per CTA."""
    origin = min(item.start_ns for item in phases)
    proc = trace.process(label, label)
    tracks = {i: trace.track(proc, i, f"CTA {i}") for i in ctas}
    # Aggregate simultaneous transitions before emitting a sample: a CTA
    # exiting at t and one entering at t must not create a spike or a gap.
    changes = defaultdict(Counter)
    for item in phases:
        i = item.cta[0]
        start, end = item.start_ns - origin, item.end_ns - origin
        if i in tracks:
            trace.slice(tracks[i], start, end, item.name, args={"cta": i, "warp": item.warp})
        changes[item.name][start] += 1
        changes[item.name][end] -= 1
    for name, events in changes.items():
        track = trace.track(proc, name, f"CTAs in {name}", counter=True)
        count = 0
        for timestamp, delta in sorted(events.items()):
            count += delta
            trace.counter(track, timestamp, count)
