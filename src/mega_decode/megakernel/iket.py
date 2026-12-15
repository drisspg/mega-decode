"""Offline IKET views for a one-dimensional grid of persistent Warpdrive CTAs."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from attn_gym.warpdrive import WarpSpecialized, plan_from_warpdrive
from attn_gym.warpdrive.profiler import parse_iket
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.pipeline import join
from attn_gym.warpdrive.profiler.ranges import Range, contained_ranges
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


def detail_tracks(
    phases: list[Range], row: list[int], detail: list[Range], origin: int, shared_tile: str | None
) -> list[Track]:
    """Link one CTA's warp-local ranges to the corresponding overview items.

    For roles walking the same tiles in order, a producer can be several phases
    ahead of compute. Match tile ordinals, never wall time across warps.
    """
    by_warp = defaultdict(list)
    for r in sorted(detail, key=lambda r: (r.warp, r.start_ns, r.end_ns)):
        by_warp[r.warp].append(r)
    reference = phases[0].warp
    names = [r.name for r in phases]
    tiles = [r for r in by_warp.get(reference, ()) if r.name == shared_tile]
    tile_slots = [slot for slot, _ in contained_ranges(phases, tiles)]
    if len(tile_slots) != len(tiles):
        raise ValueError("Expected every shared tile inside a reference phase")

    tracks = []
    for warp, ranges in by_warp.items():
        local = phases if warp == reference else [r for r in ranges if r.name in names]
        if local:
            if [r.name for r in local] != names:
                raise ValueError(f"Incomplete phase sequence on warp {warp}")
            parents, ids = local, row
        else:
            tiles = [r for r in ranges if r.name == shared_tile]
            if tiles and len(tiles) != len(tile_slots):
                raise ValueError(f"Mismatched shared tile count on warp {warp}")
            parents, ids = tiles, [row[slot] for slot in tile_slots] if tiles else []
        # At a shared timestamp a point could belong to either adjacent region
        # or neither. Only the parent markers themselves have unambiguous IDs.
        owners = {
            r: ids[j]
            for j, r in contained_ranges(parents, ranges)
            if r.duration_ns or parents[j].start_ns < r.start_ns < parents[j].end_ns
        }
        owners.update(zip(parents, ids, strict=True))
        lanes = defaultdict(list)
        for r in ranges:
            lane = "phases" if r.name in names else r.name
            lanes[lane].append(
                (r.name, (r.start_ns - origin) / 1000, (r.end_ns - origin) / 1000, owners.get(r))
            )
        # Keep the phase and tile above their children even when timestamps tie.
        for name in sorted(lanes, key=lambda n: (n != "phases", n != shared_tile)):
            tracks.append(Track(f"w{warp} {name}", lanes[name]))
    return tracks


def timeline_html(
    title: str,
    phases: list[Range],
    detail: list[Range],
    *,
    prediction: list[list[Item]],
    shared_tile: str | None = None,
) -> str:
    """Join measured phases to an independent schedule in microseconds.

    Each predicted item names its marker in kind and its work in label. CTAs
    with the same assignment sequence share a typical duration for each slot.
    """
    by_cta = [[] for _ in prediction]
    for r in phases:
        by_cta[r.cta[0]].append(r)
    groups = defaultdict(list)
    for c, (plan, track) in enumerate(zip(prediction, by_cta, strict=True)):
        track.sort(key=lambda r: (r.start_ns, r.end_ns))
        if [r.name for r in track] != [item.kind for item in plan] or any(
            a.end_ns > b.start_ns for a, b in pairwise(track)
        ):
            raise ValueError(f"Incomplete or overlapping phase sequence on CTA {c}")
        groups[tuple(item.label for item in plan)].append(c)

    origin = min(r.start_ns for r in phases)
    rows = [[] for _ in prediction]
    items, measured = [], {}
    for peers in groups.values():
        for slot, samples in enumerate(zip(*(by_cta[c] for c in peers), strict=True)):
            typical = median(r.duration_ns for r in samples) / 1000
            for r in samples:
                c = r.cta[0]
                item = prediction[c][slot]
                label = f"{item.label}\nTypical: {typical:.2f} us ({len(peers)} CTAs)"
                i = len(items)
                rows[c].append(i)
                items.append(replace(item, label=label))
                measured[i] = (c, (r.start_ns - origin) / 1000, (r.end_ns - origin) / 1000)

    details = defaultdict(list)
    for r in detail:
        details[r.cta[0]].append(r)
    page = schedule_html(
        title,
        "Measured IKET · Both compares with the schedule model · click a CTA, drag to zoom",
        items,
        rows,
        measured=measured,
        tracks={
            c: detail_tracks(by_cta[c], rows[c], ranges, origin, shared_tile)
            for c, ranges in details.items()
        },
        notes=[
            "Typical: median duration for this slot among CTAs with the same work in this capture.",
            "Each item is a phase marker, even on a CTA that skips the work. Gaps need not be idle.",
            "Inner colors follow the owning phase, not the phase directly above. Unmatched ranges are gray.",
        ],
    )
    # Keep a hairline between dense lanes where Warpdrive drops the full pixel gap.
    page = page.replace("v.lh - (v.lh > 4)", "v.lh - (v.lh > 4 ? 1 : 0.25)")
    return page.replace(
        "Predicted: the host scheduler&#x27;s cost model (estimated time per item plus a fixed "
        "wait per dependency). An estimate, not a measurement.",
        "Predicted: an estimate from the kernel schedule and calibrated costs, not this launch.",
    )
