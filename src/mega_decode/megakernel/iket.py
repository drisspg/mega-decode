"""Offline IKET views for a one-dimensional grid of persistent Warpdrive CTAs."""

from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from attn_gym.warpdrive import WarpSpecialized, plan_from_warpdrive
from attn_gym.warpdrive.profiler import parse_iket
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.pipeline import join
from attn_gym.warpdrive.profiler.ranges import Range
from attn_gym.warpdrive.schedule_html import Item, Track, schedule_html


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


def recorded_roles(op: WarpSpecialized, ranges: list[Range]) -> SimpleNamespace:
    """Give Warpdrive the recording warp IDs without mutating the cached kernel.

    The pinned writer uses the first warp of each declared role for counters
    and flows. If divergent leading warps were excluded, use the first real
    remaining recorder. Keep the original channel endpoints and cluster.
    """
    op._collect()
    recorded = {r.warp for r in ranges}
    roles = []
    for role in op._ws_roles:
        warps = sorted(recorded.intersection(role.warps))
        if not warps or warps != list(range(warps[0], role.warps.stop)):
            raise ValueError(f"Expected contiguous trailing recorders for {role.name}")
        roles.append(replace(role, first_warp=warps[0], num_warps=len(warps)))
    return SimpleNamespace(_ws_roles=roles, _ws_chans=op._ws_chans, cluster=op.cluster)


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


def timeline_html(title: str, phases: list[Range], detail: list[Range]) -> str:
    """Compare a measured phase sequence with a typical CTA from the same launch.

    Warpdrive's timeline takes one host estimate per slot. Median boundaries
    preserve order even when a CTA skips work; never sum overlapping roles.
    """
    origin = min(r.start_ns for r in phases)
    by_cta = defaultdict(list)
    for r in phases:
        by_cta[r.cta[0]].append(r)
    rows = [[] for _ in by_cta]
    items, measured = [], {}
    for slot in zip(*(by_cta[i] for i in range(len(rows))), strict=True):
        name = slot[0].name
        if any(r.name != name for r in slot):
            raise ValueError("Expected the same phase sequence on every CTA")
        start = median(r.start_ns - origin for r in slot) / 1000
        end = median(r.end_ns - origin for r in slot) / 1000
        for r in slot:
            i = len(items)
            cta = r.cta[0]
            rows[cta].append(i)
            items.append(Item(name, kind=name, start=start, end=end))
            measured[i] = (cta, (r.start_ns - origin) / 1000, (r.end_ns - origin) / 1000)

    lanes = defaultdict(lambda: defaultdict(list))
    for r in detail:
        lane = f"w{r.warp} {r.name}"
        lanes[r.cta[0]][lane].append(
            (r.name, (r.start_ns - origin) / 1000, (r.end_ns - origin) / 1000, None)
        )
    page = schedule_html(
        title,
        "Measured IKET · Predicted = median CTA in this capture · click a CTA, drag to zoom",
        items,
        rows,
        measured=measured,
        tracks={cta: [Track(k, v) for k, v in tracks.items()] for cta, tracks in lanes.items()},
        notes=[
            "Each item is a phase marker, even on a CTA that skips the work. Gaps need not be idle.",
        ],
    )
    # The pinned viewer hardcodes a scheduler-specific explanation even when
    # the caller supplies the reference. Keep the tooltips consistent too.
    default = (
        "Predicted: the host scheduler&#x27;s cost model (estimated time per item plus a fixed "
        "wait per dependency). An estimate, not a measurement."
    )
    page = page.replace(
        default,
        "Predicted: median start and end per slot across this capture's CTAs, not a throughput prediction.",
    )
    return page.replace('title="Scheduler estimate"', 'title="Median phase boundaries"').replace(
        "Predicted (model):", "Predicted (CTA median):"
    )
