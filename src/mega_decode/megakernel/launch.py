"""The host side of the megakernels' launches: instruction tables dealt to CTAs, a one-launch
dependency chain's state (``Launch``), and reading tagged scratch."""

from collections.abc import Iterable

import torch

from .table import layout_static
from .tagged import scratch_offsets


def deal(rows: list[list[int]], ctas: int) -> list[list[list[int]]]:
    """``rows`` (in dependency order) dealt round-robin over ``ctas`` lists."""
    return [rows[c::ctas] for c in range(ctas)]


def table_of(lists: list[list[list[int]]], words: int) -> torch.Tensor:
    """Per-CTA row lists (each row its first ``words - 1`` words) as an int32 ``(slots * ctas,
    words)`` table (``layout_static``), each row ending in its index."""
    return index_rows(layout_static(lists, words))


def index_rows(rows: list[list[int]], first: int = 0) -> torch.Tensor:
    """``rows`` as an int32 CPU table, each ending in its index ``first + i`` (the trace's row
    ID)."""
    rows = [row + [first + i] for i, row in enumerate(rows)]
    return torch.tensor(rows, dtype=torch.int32, device="cpu")


def tagged_values(words: torch.Tensor) -> torch.Tensor:
    """The fp32 values of int64 tagged words (``tagged.pack_tagged``: value bits low), ignoring
    their tags."""
    return words.view(torch.int32)[..., 0::2].view(torch.float32)


class Launch:
    """One kernel's instruction table (``build(op, ctas)``), tagged scratch
    (``op.scratch_shapes``: words per buffer), generation state and placeholder trace buffer,
    which a traced runner replaces with its session's. The default two state words hold
    ``[epoch, finished CTAs]`` for ``tagged.advance_epoch``; a fixed-grid Inkling visit owns
    one generation per CTA (``epoch_per_cta``). ``trace``: compile ``op`` with that trace
    backend, recording up to ``trace_events`` events per role (default: 32 per table row of a
    CTA, which covers a work item, its regions and a few ring waits). Launches sharing one must
    run one at a time in stream order. A graph owner must retire or zero both state and scratch
    in that stream before the 32-bit epoch repeats (``LaunchEpochs``)."""

    # Bound on first use: leased and private generations may issue the same readiness tag.
    leased: bool | None = None
    # Readiness flags in a model's workspace but outside the packed tagged scratch.
    epoch_flags: tuple[torch.Tensor, ...] = ()

    def __init__(
        self,
        op,
        build,
        device,
        trace: str | None = None,
        trace_events: int | None = None,
        *,
        epoch_per_cta: bool = False,
    ):
        device = torch.device(device)
        self.workspace, self.max_ctas = op.work.launch_args(device)
        self.table = build(op, self.max_ctas).to(device)
        if trace is not None:
            if trace_events is None:
                trace_events = 32 * -(-self.table.shape[0] // self.max_ctas) + 64
            op = op.with_settings(trace_backend=trace, trace_events_per_role=trace_events)
            self.workspace = op.work.launch_args(device)[0]  # the traced kernel's stream
        self.op = op
        self.offsets, size = scratch_offsets(op.scratch_shapes)
        self.scratch = torch.zeros(size, device=device, dtype=torch.int64)
        self.state = torch.zeros(
            self.max_ctas if epoch_per_cta else 2, device=device, dtype=torch.int32
        )
        self.trace_buffer = torch.zeros(1, device=device, dtype=torch.int64)

    def table_args(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        """The argument tail shared even by kernels without tagged scratch."""
        return self.table, self.workspace, self.max_ctas

    def kernel_args(self, *, trace: bool = True, state: torch.Tensor | None = None) -> tuple:
        """Tagged launch arguments, optionally using a leased generation slot.

        ``trace`` names the kernel signature, not whether tracing is active. Read the
        current buffer on every launch so a trace session can replace the placeholder.
        """
        state = self.state if state is None else state
        if trace:
            return self.trace_buffer, self.scratch, state, *self.table_args()
        return self.scratch, state, *self.table_args()

    def values(self, name: str) -> torch.Tensor:
        """The fp32 values of tagged buffer ``name``."""
        offset = self.offsets[name]
        return tagged_values(self.scratch[offset : offset + self.op.scratch_shapes[name]])


class LaunchEpochs:
    """Bound 32-bit generations across stream-ordered batches of launches, including replays.

    ``per_step`` bounds the advances of each private launch. A leased generation bank starts
    at ``arange(phases)`` and advances by ``phases`` per step before publishing ``slot + 1``.
    Reserve outside capture on the launch stream, before each batch. The reset preserves
    the pointers held by captured graphs.
    """

    def __init__(
        self,
        launches: Iterable[Launch],
        per_step: int,
        *,
        generations: torch.Tensor | None = None,
        scratch: Iterable[torch.Tensor] = (),
    ):
        self.buffers = tuple(scratch) + tuple(
            buf
            for launch in dict.fromkeys(launches)
            for buf in (launch.scratch, launch.state, *launch.epoch_flags)
        )
        self.generations = generations
        phases = 0 if generations is None else generations.numel()
        # After n steps the largest leased tag is (n + 1) * phases; zero is never a tag.
        self.capacity = (2**32 - 1 - phases) // max(per_step, phases)
        self.remaining = self.capacity

    def reserve_steps(self, steps: int) -> None:
        if not 0 <= steps <= self.capacity:
            raise ValueError(
                f"cannot reserve {steps} steps in an epoch lifetime of {self.capacity}"
            )
        if steps > self.remaining:
            for buf in self.buffers:
                buf.zero_()
            if self.generations is not None:
                generations = self.generations  # in place: graphs captured its address
                torch.arange(generations.numel(), out=generations, device=generations.device)
            self.remaining = self.capacity
        self.remaining -= steps
