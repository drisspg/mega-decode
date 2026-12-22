"""Device arguments shared by the portable and B200 row-major kernels."""

from dataclasses import dataclass

from attn_gym.warpdrive import StageView
from cutlass import Int32, cute


@dataclass(frozen=True)
class LayerParams:
    atoms: tuple
    tiles: tuple
    dest: StageView
    norms: tuple
    x: cute.Tensor
    scratch: tuple
    keys: cute.Tensor | tuple  # BF16, or NVFP4 (codes, scales)
    values: cute.Tensor | tuple
    pos: cute.Tensor | tuple
    freq: cute.Tensor
    state: cute.Tensor
    window: Int32
    rope: Int32
    taps: cute.Tensor
    tap: Int32


@dataclass(frozen=True)
class PortableParams(LayerParams):
    scales: tuple


@dataclass(frozen=True)
class ProjectionParams:
    atoms: tuple
    tiles: tuple
    dest: StageView
    x: cute.Tensor
    out: cute.Tensor
    norm: tuple
