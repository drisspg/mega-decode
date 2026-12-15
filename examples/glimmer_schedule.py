"""Estimate W1 phases of the fixed B200 probe, without reading its trace.

Warpdrive describes roles and rings. Glimmer owns the cross-CTA dependencies
inside compute. Model those at projection boundaries, not as a simulation of
individual TMA requests. All times are in microseconds.

Costs are rounded from separate B200 roles captures (2026-12-15, T16 at 63,
Torch 2.15, CuTeDSL 4.8.1). To recalibrate, run inspect_glimmer_layer --capture:
use W1 owner durations for local work, and divide useful BF16 bytes by the
interval from input readiness to the last owner for each projection. Effective
rates include overlap, startup and ring stalls; they are not DRAM counters.
"""

from attn_gym.warpdrive.schedule_html import Item

from examples.trace_glimmer_layer import CTAS
from mega_decode.glimmer import target_sm100 as target
from mega_decode.megakernel.constants import COMPUTE_WARPS, ROWS


def predict(variant: str, *, trace_waits: bool) -> list[list[Item]]:
    """One row per CTA. A marker can start long before its inputs are ready."""
    packed = variant == "packed"
    grid = range(CTAS[variant])
    schedule = [[] for _ in grid]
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

    def sync() -> None:
        # In roles captures most of the row barrier appears as a gap. With
        # named-barrier tracing it falls inside the enclosing grid.sync.
        if not packed:
            ready = max(time) + 1.5
            for c in grid:
                mark(c, "grid.sync", ready if trace_waits else time[c] + 0.1)
                time[c] = ready
            return
        for c in grid:
            mark(c, "handoff", time[c] + 0.3)

    def project(name: str, rows: int, cols: int, rate: float) -> None:
        # Count both SwiGLU matrices in cols. Packed owners process all three
        # pairs together. Row-major CTAs take one tile per round-robin wave.
        width = target.M if packed else ROWS
        tiles = rows // width
        ready = max(time)
        for c in grid:
            if packed:
                if name == "mlp.gate_up":
                    owns = c < target.SHARED_CTAS or c >= target.MLP_CTAS
                else:
                    owns = c < tiles
                count = int(owns)
                volume = rows * cols * 2
            else:
                count = len(range(c, tiles, len(grid)))
                # The two partial waves (72 and 80 CTAs) cost roughly three
                # quarters of a full wave despite moving fewer bytes.
                active = min(len(grid), tiles - (count - 1) * len(grid))
                charged = (count - 1) * len(grid) + max(active, 0.75 * len(grid))
                volume = charged * width * cols * 2
            end = ready + volume / (rate * 1e6) if count else time[c]
            mark(c, name, end, f"tiles: {count}" if count else "skip")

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
    sync()
    project("out.proj", target.H, target.Q, 6.0 if packed else 5.0)
    sync()
    local("residual.norm", tokens, 2.0 if packed else 6.0)
    sync()
    project("mlp.gate_up", target.I, 2 * target.H, 8.0 if packed else 6.35)
    sync()
    project("mlp.down", target.H, target.I, 7.5 if packed else 4.6)
    sync()
    local("residual.out", tokens, 2.0 if packed else 3.5)
    return schedule
