"""A decode KV cache whose layers store BF16 or NVFP4, in PyTorch only: the bit-exact oracle of
the NVFP4 storage format and the host's view of a cache that mixes both. Imports no CuTeDSL, so
loaders, oracles and servers can use it; a family's kernels own the device side.

NVFP4 storage quantizes each 16-channel block of a head (``formats.KV_BLOCK``) on its own, with a
unit global scale, so a row never depends on its neighbours and can be written once:

    m     = max |x|                              fp32, over the block's 16 BF16 channels
    s     = e4m3(clamp(m / 6, 0, 448))           the scale byte, to nearest even
    q     = e2m1(clamp(x / fp32(s), -6, 6))      a code nibble, to nearest even, sign in bit 3
    value = e2m1 * fp32(s)                       exact in BF16

A block whose scale rounds to zero (``m <= 6 * 2^-10``) stores sixteen +0 codes. Both divisions
are IEEE fp32 divisions, each rounded once to nearest even, never a product with a reciprocal:
the two differ where a quotient lands exactly on an E2M1 tie. NaN inputs are outside the contract.

    codes   uint8 [..., head_dim / 2]    channel 2j in the low nibble, 2j + 1 in the high
    scales  e4m3  [..., head_dim / 16]
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

from .formats import BF16, KV_BLOCK, KV_FORMATS, NVFP4
from .paging import kv_alloc

E2M1_MAX = 6.0
E4M3_MAX = 448.0
# The upper bounds of the magnitudes rounding to E2M1 codes 0-6 (0, 0.5, 1, 1.5, 2, 3, 4; the
# rest round to code 7, 6.0), and whether a tie at the bound rounds down, to the even code.
E2M1_BOUNDS = ((0.25, True), (0.75, False), (1.25, True), (1.75, False), (2.5, True),
               (3.5, False), (5.0, True))  # fmt: skip


@dataclass(frozen=True)
class NVFP4Planes:
    """K or V of some layers in NVFP4 storage (module docstring): two tensors sharing every axis
    but the last, each with a unit inner stride."""

    codes: torch.Tensor  # uint8 [..., head_dim / 2]
    scales: torch.Tensor  # float8_e4m3fn [..., head_dim / 16]

    def __post_init__(self):
        codes, scales = self.codes, self.scales
        if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"NVFP4 planes are uint8 codes and float8_e4m3fn scales, not {codes.dtype} and "
                f"{scales.dtype}"
            )
        if codes.device != scales.device:
            raise ValueError(f"NVFP4 planes on {codes.device} and {scales.device}")
        block_codes = KV_BLOCK // 2
        if (
            codes.shape[:-1] != scales.shape[:-1]
            or codes.shape[-1] != block_codes * scales.shape[-1]
        ):
            raise ValueError(
                f"NVFP4 codes {tuple(codes.shape)} need scales [..., head_dim / {KV_BLOCK}] for "
                f"each {KV_BLOCK}-channel block, not {tuple(scales.shape)}"
            )
        if codes.stride(-1) != 1 or scales.stride(-1) != 1:
            raise ValueError("NVFP4 planes need a unit stride along their last axis")

    @classmethod
    def empty(
        cls, shape: tuple[int, ...], device: torch.device | str, *, axis: int
    ) -> "NVFP4Planes":
        """Planes for BF16 ``shape`` ``[..., head_dim]`` whose every block is zero, on the current
        page pool if there is one (``paging.kv_alloc``; ``axis`` is the position axis). Always
        zeroed: an uninitialized scale byte can be NaN, which masking does not remove."""
        *prefix, head_dim = shape
        if head_dim % KV_BLOCK:
            raise ValueError(f"head_dim {head_dim} is not a multiple of {KV_BLOCK}")

        def plane(channels: int, dtype: torch.dtype) -> torch.Tensor:
            return kv_alloc((*prefix, channels), dtype, device, axis=axis, zero=True)

        return cls(
            plane(head_dim // 2, torch.uint8), plane(head_dim // KV_BLOCK, torch.float8_e4m3fn)
        )

    @property
    def head_dim(self) -> int:
        return 2 * self.codes.shape[-1]

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.scales.nbytes

    def map(self, view: Callable[[torch.Tensor], torch.Tensor]) -> "NVFP4Planes":
        """Both planes under a ``view`` that leaves the last axis alone."""
        return NVFP4Planes(view(self.codes), view(self.scales))


def round_e2m1(q: torch.Tensor) -> torch.Tensor:
    """uint8 E2M1 codes of fp32 ``q`` in [-6, 6], rounded to nearest even: the magnitude's index
    in (0, 0.5, 1, 1.5, 2, 3, 4, 6) with the sign in bit 3, so a negative that rounds to zero
    stores -0."""
    magnitude = q.abs()
    code = torch.zeros(q.shape, dtype=torch.uint8, device=q.device)
    for bound, tie_down in E2M1_BOUNDS:
        code += ~((magnitude <= bound) if tie_down else (magnitude < bound))
    return code | (q.signbit().to(torch.uint8) << 3)


def e2m1_value(code: torch.Tensor) -> torch.Tensor:
    """fp32 values of E2M1 codes. Arithmetic rather than a table, which a CUDA graph capture
    could not copy to the device: 0.5 c below 2, else ``2^(c // 2 - 1) (1 + (c % 2) / 2)``."""
    c = (code & 7).float()
    exponent = torch.floor(c / 2)
    magnitude = torch.where(
        c < 2, c * 0.5, torch.exp2(exponent - 1) * (1 + (c - 2 * exponent) / 2)
    )
    return torch.where(code >= 8, -magnitude, magnitude)


def quantize_nvfp4_kv(x: torch.Tensor) -> NVFP4Planes:
    """BF16 K or V ``[..., head_dim]`` in NVFP4 storage (module docstring), bit for bit."""
    if x.dtype != torch.bfloat16:
        raise ValueError(f"NVFP4 KV storage quantizes BF16 K or V, not {x.dtype}")
    if x.shape[-1] % KV_BLOCK:
        raise ValueError(f"head_dim {x.shape[-1]} is not a multiple of {KV_BLOCK}")
    blocks = x.float().unflatten(-1, (-1, KV_BLOCK))
    # A tensor divisor: CUDA lowers division by a Python scalar to a product with fp32(1 / 6).
    # Filled on the device, unlike new_tensor's host copy, which a CUDA graph cannot capture.
    peak = blocks.abs().amax(-1)
    scales = (peak / peak.new_full((), E2M1_MAX)).clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn)
    scale = scales.float()[..., None]
    codes = round_e2m1((blocks / scale).clamp(-E2M1_MAX, E2M1_MAX))
    codes = torch.where(scale == 0, 0, codes).flatten(-2)
    return NVFP4Planes(codes[..., 0::2] | (codes[..., 1::2] << 4), scales)


def dequantize_nvfp4_kv(planes: NVFP4Planes) -> torch.Tensor:
    """The BF16 ``[..., head_dim]`` values NVFP4 planes store: exact, each has at most 6
    significant bits and a magnitude of 0 or in [2^-10, 2688]."""
    codes = torch.stack((planes.codes & 0xF, planes.codes >> 4), dim=-1).flatten(-2)
    blocks = e2m1_value(codes).unflatten(-1, (-1, KV_BLOCK)) * planes.scales.float()[..., None]
    return blocks.flatten(-2).to(torch.bfloat16)


def fake_quant_kv(x: torch.Tensor) -> torch.Tensor:
    """BF16 ``x`` as an NVFP4 cache would return it."""
    return dequantize_nvfp4_kv(quantize_nvfp4_kv(x))


def bytes_per_token(fmt: str, nkv: int, head_dim: int) -> int:
    """Bytes one layer stores per token for its keys and values together (K + V, ``nkv`` KV
    heads): 2 bytes a channel in BF16; in NVFP4 half a byte a channel and a scale byte per
    ``KV_BLOCK`` channels, 9/32 of BF16."""
    if fmt == BF16:
        return 2 * nkv * head_dim * 2
    if fmt == NVFP4:
        if head_dim % KV_BLOCK:
            raise ValueError(f"head_dim {head_dim} is not a multiple of {KV_BLOCK}")
        return 2 * nkv * (head_dim // 2 + head_dim // KV_BLOCK)
    raise ValueError(f"KV format {fmt!r} is not one of {KV_FORMATS}")


KVStore = torch.Tensor | NVFP4Planes


def planes(store: KVStore) -> tuple[torch.Tensor, ...]:
    """The tensors backing K or V of a group."""
    return (store,) if isinstance(store, torch.Tensor) else (store.codes, store.scales)


def viewed(store: KVStore, view: Callable[[torch.Tensor], torch.Tensor]) -> KVStore:
    return view(store) if isinstance(store, torch.Tensor) else store.map(view)


@dataclass(frozen=True)
class KVGroup:
    """The layers of a cache that share a format and a capacity, stacked along axis 0."""

    fmt: str  # one of formats.KV_FORMATS
    rows: int  # positions each layer holds
    k: KVStore  # BF16 [layers, ..., head_dim] or NVFP4Planes of that shape
    v: KVStore

    def __post_init__(self):
        if self.fmt not in KV_FORMATS:
            raise ValueError(f"KV format {self.fmt!r} is not one of {KV_FORMATS}")
        for store in (self.k, self.v):
            if (self.fmt == NVFP4) != isinstance(store, NVFP4Planes):
                raise ValueError(f"a {self.fmt} KV group cannot hold {type(store).__name__}")
            if self.fmt == BF16 and store.dtype != torch.bfloat16:
                raise ValueError(f"a bf16 KV group cannot hold {store.dtype}")
        k, v = planes(self.k), planes(self.v)
        if [t.shape for t in k] != [t.shape for t in v] or k[0].device != v[0].device:
            raise ValueError("K and V of a group differ in shape or device")

    @property
    def layers(self) -> int:
        return planes(self.k)[0].shape[0]

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def view(self, view: Callable[[torch.Tensor], torch.Tensor]) -> "KVGroup":
        return KVGroup(self.fmt, self.rows, viewed(self.k, view), viewed(self.v, view))


@dataclass(frozen=True)
class LayeredKV:
    """K and V of every attention layer, where each layer picks its storage format and
    capacity. Layers alike in both share the tensors of one group, so a kernel maps a group
    once and the cache stays a handful of allocations."""

    groups: tuple[KVGroup, ...]
    where: tuple[tuple[int, int], ...]  # layer -> (group, layer within the group)
    # The position axis of every plane, counted from the end so that slot views keep it.
    # -3 is [layer, (sequence), position, KV head, channel].
    axis: int = -3

    def __post_init__(self):
        if not self.groups:
            raise ValueError("a KV cache needs at least one group")
        if self.axis >= -1:
            raise ValueError(f"position axis {self.axis} must precede the channels, from the end")
        for group in self.groups:
            if any(t.shape[self.axis] != group.rows for t in planes(group.k)):
                raise ValueError(
                    f"a {group.fmt} group of {group.rows} rows has K "
                    f"{tuple(planes(group.k)[0].shape)} along axis {self.axis}"
                )
        owned = [(g, i) for g, group in enumerate(self.groups) for i in range(group.layers)]
        if sorted(self.where) != owned:
            raise ValueError("where must name each layer of each group exactly once")

    def layer(self, index: int) -> tuple[str, KVStore, KVStore]:
        """``(fmt, k, v)`` of one layer, as views."""
        group_index, local = self.where[index]
        group = self.groups[group_index]
        return group.fmt, viewed(group.k, lambda t: t[local]), viewed(group.v, lambda t: t[local])

    def slot(self, index: int | slice) -> "LayeredKV":
        """A view of one sequence, or of a compact prefix of them, in a batched cache, whose
        sequence axis follows the layer axis."""
        groups = tuple(group.view(lambda t: t[:, index]) for group in self.groups)
        return LayeredKV(groups, self.where, self.axis)

    @property
    def nbytes(self) -> int:
        return sum(group.nbytes for group in self.groups)

    def session_views(self, length: int) -> Iterator[torch.Tensor]:
        """Every backing tensor narrowed to the rows a ``length``-token history occupies: what
        a server saves to resume it (``serve.Server.session_tensors``). A ring that has wrapped
        is live throughout, and a scheduler reserving rows ahead of a history
        (``scheduler.Scheduler._grow``) may ask for more than a group holds."""
        for group in self.groups:
            rows = min(length, group.rows)
            for tensor in (*planes(group.k), *planes(group.v)):
                yield tensor.narrow(self.axis, 0, rows)

    @property
    def k(self) -> torch.Tensor:
        """The keys of a cache that is one BF16 group, as its ``[layer, ...]`` tensor."""
        return self.single_bf16().k

    @property
    def v(self) -> torch.Tensor:
        return self.single_bf16().v

    def single_bf16(self) -> KVGroup:
        if len(self.groups) != 1 or self.groups[0].fmt != BF16:
            raise ValueError(
                "only a cache of one bf16 group has k and v tensors; read layer(i) of "
                f"{[group.fmt for group in self.groups]}"
            )
        return self.groups[0]
