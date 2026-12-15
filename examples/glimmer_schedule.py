"""Estimate W1 phases of the fixed B200 probe, without reading its trace.

Warpdrive describes roles and rings. Glimmer owns the cross-CTA dependencies
inside compute. Model those at projection boundaries, not as a simulation of
individual TMA requests. All times are in microseconds.

Costs are rounded from separate B200 roles captures (2026-12-15, T16 at 63,
Torch 2.15, CuTeDSL 4.8.1). To recalibrate, run inspect_glimmer_layer --capture:
use W1 owner durations for local work. For projection rates in TB/s, divide
the modeled byte volume (including the partial-wave charge below) by the
interval from input readiness to the last owner. These effective rates
include overlap, startup and ring stalls; they are not DRAM counters.
"""

from collections import Counter

from attn_gym.warpdrive.schedule_html import Item

from examples.trace_glimmer_layer import CTAS
from mega_decode.glimmer import target_sm100 as target
from mega_decode.megakernel.constants import COMPUTE_WARPS, ROWS, STAGE_BYTES


def predict(variant: str, *, trace_waits: bool) -> tuple[list[list[Item]], list[Counter[str]]]:
    """Return W1 phase estimates and expected channel epoch counts per CTA.

    A marker can start long before its inputs are ready.
    """
    packed = variant == "packed"
    grid = range(CTAS[variant])
    schedule = [[] for _ in grid]
    epochs = [Counter() for _ in grid]
    gate_up = set(range(target.SHARED_CTAS)) | set(range(target.MLP_CTAS, target.FULL_CTAS))
    time = [0.0 for _ in grid]
    tokens = range(target.T)
    queries = range(target.T * target.TargetKernel.nq // COMPUTE_WARPS)
    kv_start = len(queries) if packed else 0
    kv = range(kv_start, kv_start + target.T * target.TargetKernel.nkv // COMPUTE_WARPS)

    def mark(c: int, name: str, end: float, work: str = "") -> None:
        label = f"{name} · {work}" if work else name
        schedule[c].append(Item(label, kind=name, start=time[c], end=end))
        time[c] = end

    def local(name: str, owners: range, duration: float) -> None:
        for c in grid:
            active = c in owners
            mark(c, name, time[c] + (duration if active else 0), "owner" if active else "skip")

    def sync(prefetch: str = "", owners: range | set[int] = range(0)) -> None:
        # In roles captures most of the row barrier appears as a gap. With
        # named-barrier tracing it falls inside the enclosing grid.sync.
        if not packed:
            ready = max(time) + 1.5
            for c in grid:
                mark(c, "grid.sync", ready if trace_waits else time[c] + 0.1)
                time[c] = ready
            return
        for c in grid:
            mark(c, "handoff", time[c] + 0.3, prefetch if c in owners else "")

    # Q/K/V/gate form one round-robin sequence on the first 136 CTAs.
    width = target.M if packed else ROWS
    qkvg = [
        name
        for name, (n, _) in zip(("Q", "K", "V", "gate"), target.SHAPES[:4], strict=True)
        for _ in range(n // width)
    ]

    def project(name: str, rows: int, k: int, rate: float) -> None:
        # A gate/up tile shares its activations across both matrices, and on
        # the packed path across three pairs of output tiles.
        paired = name == "mlp.gate_up"
        tile_rows = width * (target.I // target.H if paired and packed else 1)
        tile_bytes = tile_rows * k * 2 * (2 if paired else 1)
        tiles = rows // tile_rows
        ready = max(time)
        for c in grid:
            if packed:
                count = int(c in gate_up if paired else c < tiles)
                charged = tiles
            else:
                count = len(range(c, tiles, len(grid)))
                # The two partial waves (72 and 80 CTAs) cost roughly three
                # quarters of a full wave despite moving fewer bytes.
                previous = (count - 1) * len(grid)
                active = min(len(grid), tiles - previous)
                charged = previous + max(active, 0.75 * len(grid))
            if not count:
                mark(c, name, time[c], "skip")
                continue
            work = f"tiles: {count}"
            if name == "qkv.gate":
                work = " + ".join(qkvg[c :: target.QKVG_CTAS])
            mark(c, name, ready + charged * tile_bytes / (rate * 1e6), work)
            epochs[c]["w"] += count * (tile_bytes // STAGE_BYTES)
            if packed:
                epochs[c]["acc"] += count
                epochs[c]["b"] += count * (k // target.K)

    local("input.norm", tokens, 1.6 if packed else 2.0)
    sync()
    project("qkv.gate", 2 * (target.Q + target.KV), target.H, 5.7 if packed else 4.6)
    if not packed:
        sync()
    for c in grid:
        # Packed Q owners also wait for gate and the appended KV. Other
        # CTAs still publish their projection counters.
        if c in queries and c in kv:
            work, cost = "Q + KV", 2.5
        elif c in queries:
            work, cost = "Q", 4.0 if packed else 1.5
        elif c in kv:
            work, cost = "KV", 3.0
        else:
            work, cost = ("publish", 1.3) if packed else ("skip", 0.0)
        mark(c, "qkv.prepare", time[c] + cost, work)
    if not packed:
        sync()
    local("attention", queries, 2.5 if packed else 3.0)
    # CTAs with no attention work can issue their gate/up hints earlier.
    readers = target.MLP_CTAS // 2
    sync("prefetch.gu", set(range(readers)) | set(range(kv.stop, kv.stop + readers)))
    project("out.proj", target.H, target.Q, 6.0 if packed else 5.0)
    sync()
    local("residual.norm", tokens, 2.0 if packed else 6.0)
    sync("prefetch.gu", range(target.T, target.T + readers))
    project("mlp.gate_up", target.I, target.H, 8.0 if packed else 6.35)
    sync("prefetch.down", gate_up)
    project("mlp.down", target.H, target.I, 7.5 if packed else 4.6)
    sync("prefetch.next", range(target.T, target.T + target.QKVG_CTAS // 2))
    local("residual.out", tokens, 2.0 if packed else 3.5)
    return schedule, epochs
