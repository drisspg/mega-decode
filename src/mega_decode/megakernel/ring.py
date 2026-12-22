"""The weight ring: its depth in the shared-memory budget, its stage layouts, TMA atoms and
partitions, and the load warp's loads of 16 KB stages (``constants``) of weight or KV tiles,
whole or as ``multi_gemv``'s swizzled boxes, into a ``Ring`` the compute warps consume."""

from collections.abc import Callable

import cutlass
from attn_gym.warpdrive import Ring, SmemPlan, StageView, Tma, Warps, unchecked
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles
from cutlass import BFloat16, Int64, cute
from cutlass.cute.nvgpu import cpasync

from .constants import (
    BLOCK,
    BOX,
    EVICT_FIRST,
    HEAD_DIM,
    MAX_STAGES,
    QBOX,
    ROWS,
    SMEM_HEADROOM,
    STAGE_BYTES,
    TILE_K,
)


@cute.jit
def load_tiles(w, atom, tiles, row, k0, count: cutlass.Constexpr, buffer: cutlass.Constexpr,
               policy: cutlass.Constexpr = EVICT_FIRST):  # fmt: skip
    """``count`` stages of tiles ``(row, k0 + k)`` into the ring's ``buffer`` view with the L2
    cache ``policy``: weights and KV rows are read once per launch, hence evict-first."""
    for k in cutlass.range_constexpr(count):
        with w.produce() as h:
            cute.copy(
                atom,
                tiles[None, row, k0 + k],
                h.view(buffer),
                tma_bar_ptr=h.barrier,
                cache_policy=Int64(policy),
            )
    return w


class InsufficientSharedMemory(ValueError):
    """The minimum weight ring and its fixed storage exceed the device's SMEM budget."""


def ring_stages(fixed: int, stages: int | None, *, smem_bytes: int, min_stages: int = 2) -> int:
    """Depth of a weight ring of ``STAGE_BYTES`` stages beside ``fixed`` bytes of other shared
    memory: ``stages``, by default as many as fit in ``smem_bytes`` up to ``MAX_STAGES``."""
    fit = (smem_bytes - fixed - SMEM_HEADROOM) // STAGE_BYTES
    if fit < min_stages:
        required = fixed + SMEM_HEADROOM + min_stages * STAGE_BYTES
        raise InsufficientSharedMemory(
            f"kernel needs at least {required} bytes of shared memory, has {smem_bytes}"
        )
    stages = min(MAX_STAGES, fit) if stages is None else stages
    if not min_stages <= stages <= fit:
        raise ValueError(f"stages must be in [{min_stages}, {fit}], got {stages}")
    return stages


def weight_stages(stages: int) -> cute.Layout:
    """The ring's ``stages`` weight stages as row-major ``(ROWS, TILE_K, stages)`` bf16 tiles."""
    return cute.make_ordered_layout((ROWS, TILE_K, stages), order=(1, 0, 2))


def kv_stages(stages: int) -> cute.Layout:
    """The ring's ``stages`` KV stages as row-major ``(BLOCK, HEAD_DIM, stages)`` bf16 blocks."""
    return cute.make_ordered_layout((BLOCK, HEAD_DIM, stages), order=(1, 0, 2))


def tma_atom(src, box: tuple[int, ...]) -> tuple:
    """TMA ``(atom, tensor)`` loading ``box`` tiles of ``src`` into row-major SMEM."""
    smem = cute.make_ordered_layout(box, order=tuple(reversed(range(len(box)))))
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), src, smem, box)


@cute.jit
def load_boxes(w, atom, tiles, row, k0, count: cutlass.Constexpr, buffer: cutlass.Constexpr,
               *, pad_k: cutlass.Constexpr = False):  # fmt: skip
    """``load_tiles`` of ``count`` 16 KB stages, each as ``TILE_K // BOX`` swizzled TMA boxes
    (``multi_gemv``) into the ring's view ``buffer``: box ``i`` of stage ``k`` is tile ``(row,
    (k0 + k) * boxes + i)``. With ``pad_k``, load the whole row from K=0, rounding its last
    stage up with TMA zero fill."""
    boxes = TILE_K // BOX
    if cutlass.const_expr(pad_k):
        expected = -(-tiles.shape[2] // boxes)
        if cutlass.const_expr(k0 != 0 or count != expected):
            raise ValueError(f"pad_k needs {expected} stages from zero, got {count} from {k0}")
        row_tiles = tiles[None, row, None]
    for k in cutlass.range_constexpr(count):
        with w.produce() as h:
            stage = h.view(buffer)
            for i in cutlass.range_constexpr(boxes):
                if cutlass.const_expr(pad_k and k * boxes + i >= tiles.shape[2]):
                    with unchecked(
                        "bounds", reason="TMA zero-fills the last weight stage's K tail"
                    ):
                        src = row_tiles[None, k * boxes + i]
                else:
                    src = tiles[None, row, (k0 + k) * boxes + i]
                cute.copy(
                    atom,
                    src,
                    stage[None, i],
                    tma_bar_ptr=h.barrier,
                    cache_policy=Int64(EVICT_FIRST),
                )
    return w


def box_layout(stages: int | None = None, *, dtype=BFloat16):
    """Swizzled TMA box of 128-byte rows of bf16 values or packed 32-bit words.
    With ``stages``, group four boxes into each 16 KB weight stage."""
    box = BOX if dtype is BFloat16 else QBOX
    shape = (ROWS, box) if stages is None else (ROWS, box, TILE_K // BOX, stages)
    layout = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)


def panel_layout(tile: tuple[int, int, int], stages: int | None = None) -> cute.Layout:
    """Swizzled (row, BOX column, box) stage of BF16 tiles that one TMA fills."""
    shape = tile if stages is None else (*tile, stages)
    physical = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(box_layout().inner, 0, physical)


def panel_atom(src: cute.Tensor, tile: tuple[int, int, int]) -> tuple:
    """TMA ``(atom, tensor)`` loading whole ``panel_layout`` stages of a BF16 matrix."""
    # Split K into BOX contiguous columns and a box index. One TMA loads all the
    # boxes and zero-fills partial rows without crossing a matrix boundary.
    view = cute.flatten(cute.logical_divide(src, (None, BOX)))
    return cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), view, panel_layout(tile), tile
    )


def swizzled_atom(src, dtype=BFloat16) -> tuple:
    """TMA ``(atom, tensor)`` loading tiles of ``src`` into ``box_layout`` boxes."""
    smem = box_layout(dtype=dtype)
    return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), src, smem, smem.shape)


def tma_partition(atom, smem, gtensor, box: tuple[int, ...]) -> tuple:
    """TMA ``atom``'s ``(SMEM, GMEM)`` partitions: the stages of ``smem`` (box modes first),
    and ``gtensor``'s ``box`` tiles, ``(TMA, tile coordinates...)``."""
    rank = len(box)
    tiles = cute.local_tile(gtensor, box, (None,) * rank)
    return tma_partition_tiles(atom, smem, tiles, rank)


@cute.jit
def partition_panels(atoms, sources, smem, tile: cutlass.Constexpr):
    """Each matrix's (TMA, row tile, K stage) tiles, and the stages they share."""
    parts = [tma_partition(a, smem, src, tile) for a, src in zip(atoms, sources)]
    return tuple(src[None, None, 0, None] for _, src in parts), StageView(parts[0][0], axis=1)


class WeightRingPlan(Ring):
    """A Warpdrive ring for complete 32-row BF16 tiles, streamed from column zero.

    ``W`` owns the storage. Boxed GEMVs load and consume it through the overlapping
    swizzled ``WS`` view. One tile or four boxes contribute the same 16 KiB to the stage
    barrier. Warpdrive fences generic reads on release before TMA refills the stage.
    """

    def __init__(self, plan: SmemPlan, stages: int, *, boxed: bool = False):
        self.boxed = boxed
        weights = plan.buffer("W", BFloat16, align=1024)
        buffers = {"W": weights}
        if boxed:
            buffers["WS"] = plan.buffer("WS", BFloat16, align=1024, overlaps=weights)
        super().__init__(stages, Tma(STAGE_BYTES), Warps, buffer=buffers)

    @property
    def view(self) -> str:
        return "WS" if self.boxed else "W"

    def layouts(self) -> dict:
        layouts = {"W": weight_stages(self.n)}
        if self.boxed:
            layouts["WS"] = box_layout(self.n)
        return layouts

    def atom(self, src: cute.Tensor) -> tuple:
        return swizzled_atom(src) if self.boxed else tma_atom(src, (ROWS, TILE_K))

    def partition(
        self, buffer: Callable[[str], cute.Tensor], atom: cute.CopyAtom, src: cute.Tensor
    ) -> tuple[StageView, cute.Tensor]:
        box = (ROWS, BOX if self.boxed else TILE_K)
        smem, tiles = tma_partition(atom, buffer(self.view), src, box)
        return StageView(smem, axis=cute.rank(smem) - 1), tiles

    def bind(self, w, stages: StageView):
        return w.views(**{self.view: stages})

    def load_rows(self, w, atom, tiles, tile, k_tiles: int):
        """Stream ``k_tiles`` stages of row tile ``tile`` and return the advanced producer."""
        load = load_boxes if self.boxed else load_tiles
        return load(w, atom, tiles, tile, 0, k_tiles, self.view)
