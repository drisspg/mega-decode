"""Bind Glimmer weights, projection groups and scratch to the prefill GEMMs."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from attn_gym.warpdrive.primitives.ragged_tma import new_tma_slots

from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware

from . import modelopt, prefill_gemm, ref
from .prefill_config import CAPACITY
from .prefill_gemm import (
    Activations,
    Dense,
    Gemm,
    NativeGemm,
    Pipeline,
    Store,
    SwiGLU,
    valid_tiles,
)


def eligible_shape(weight: modelopt.Projection, device: torch.device) -> tuple[int, int] | None:
    """The logical N, K if every TMA plane meets the kernel's storage contract."""
    if isinstance(weight, modelopt.NVFP4):
        n, pairs = weight.weight.shape
        k = pairs * 2
        planes = weight.weight, weight.weight_scale
    elif isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
        match weight.shape:
            case n, k:
                pass
            case tiles_k, tiles_n, 256, 64:
                n, k = tiles_n * 64, tiles_k * 256
            case _:
                return None
        planes = (weight,)
    else:
        return None
    if not valid_tiles(n, k) or any(
        t.device != device or not t.is_contiguous() or t.data_ptr() % 16 for t in planes
    ):
        return None
    return n, k


def _native_scales(weights: list[modelopt.NVFP4]) -> dict[modelopt.NVFP4, float]:
    """Read the input scales once at load, excluding signed E4M3 weight planes.

    Block16 reads unsigned scales. A sign bit, including -0, requires BF16
    products instead. Zero is not a valid ModelOpt input scale, so it can
    mark an ineligible matrix in the same device-to-host transfer.
    """
    if not weights:
        return {}
    inputs = torch.stack([w.input_scale for w in weights])
    minima = torch.stack([w.weight_scale.view(torch.int8).amin() for w in weights])
    scales = torch.where(minima < 0, 0.0, inputs).tolist()
    return {w: scale for w, scale in zip(weights, scales, strict=True) if scale > 0}


@dataclass(frozen=True)
class Group:
    """One input preparation, an operand tuple per product, and one grid of outputs."""

    op: Pipeline
    operands: tuple[tuple[torch.Tensor, ...], ...]
    outputs: tuple[modelopt.Projection, ...]
    act: torch.Tensor | None = None
    encoder: Activations | None = None


def plan(
    weight: torch.Tensor | modelopt.NVFP4,
    shape: tuple[int, int],
    native_scales: dict[modelopt.NVFP4, float],
) -> Group:
    """Bind a kernel, its weight views and any activation encoder once at load."""
    n, k = shape
    if isinstance(weight, torch.Tensor):
        op = Dense.get_or_build((n,), k, weight.ndim == 4, **STRICT_CHECKS)
        # This view carries storage only. Dense restores the packed strides for TMA.
        return Group(op, ((weight.view(n, k),),), (weight,))
    native = weight in native_scales
    kernel = NativeGemm if native else Gemm
    op = kernel.get_or_build((n,), k, **STRICT_CHECKS)
    scale = weight.weight_scale_2
    act = weight.input_scale
    encoder = None
    if act is not None:
        scale = scale * act
        act = act.view(1)
        encoder = Activations.get_or_build(native=native, **STRICT_CHECKS)
    operands = (
        weight.weight.view(torch.bfloat16),
        weight.weight_scale.view(torch.uint8),
        scale.view(1),
    )
    return Group(op, (operands,), (weight,), act, encoder)


Operand = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Prepared:
    """Ready for MMA, not for linear: even a BF16 operand may already be quantized."""

    data: Operand


@dataclass(frozen=True)
class Buffers:
    """One chunk's projection destinations and serially reused activation storage."""

    outputs: dict[modelopt.Projection, torch.Tensor]
    encoded: dict[Activations, Operand]


class Projections:
    """A stream-ordered set of projections sharing one live count and TMA workspace.

    The caller sets ``live[0]`` on device before a chunk. Inputs may have up to
    CAPACITY rows. Only the live prefix of each fresh output is initialized.
    Ineligible weights are dropped at binding and use the reference projection.
    """

    def __init__(
        self,
        weights: Iterable[modelopt.Projection],
        live: torch.Tensor,
        layers: Iterable[ref.Layer] = (),
    ):
        if live.dtype != torch.int32 or live.shape != (1,):
            raise ValueError("expected one int32 live count")
        self.live = live
        hw = hardware(live.device)
        if not hw.tcgen05:
            raise ValueError("Glimmer prefill GEMM requires SM100 or SM103")
        self.arch = hw.gpu_arch
        singles = Counter(weights)
        eligible = {w: shape for w in singles if (shape := eligible_shape(w, live.device))}
        self.native_scales = _native_scales(
            [w for w in eligible if isinstance(w, modelopt.NVFP4) and w.input_scale is not None]
        )
        self.args = {w: plan(w, shape, self.native_scales) for w, shape in eligible.items()}
        self.groups: dict[tuple[modelopt.Projection, ...], Group] = {}
        self.fanouts = self.pairs = 0
        for layer in layers:
            inputs = layer.q, layer.k, layer.v, layer.gate
            if self._bind_group(inputs, Store):
                singles.subtract(inputs)
                self.fanouts += 1
            pair = layer.gate_proj, layer.up_proj
            if self._bind_group(pair, SwiGLU):
                singles.subtract(pair)
                self.pairs += 1
        # A tied weight can still be needed separately elsewhere in the schedule.
        self.launches = [m.op for w, m in self.args.items() if singles[w]]
        self.launches.extend(g.op for g in self.groups.values())
        slots = max((op.slots for op in self.launches), default=0)
        self.slots = new_tma_slots(slots, live.device)

    def _bind_group(self, weights: tuple[modelopt.Projection, ...], epilogue: type[Store]) -> bool:
        """Only like sources with the same input preparation can share a launch."""
        if any(w not in self.args for w in weights):
            return False
        matrices = [self.args[w] for w in weights]
        first = matrices[0].op
        if any(m.op.source != first.source or m.op.k != first.k for m in matrices):
            return False
        if epilogue not in first.epilogues or (epilogue is Store and not first.supports_fanout):
            return False
        if epilogue.arity > 1 and any(m.op.n != first.n for m in matrices):
            return False
        if any(m.encoder is not None for m in matrices):
            scale = self.native_scales.get(weights[0])
            if scale is None or any(self.native_scales.get(w) != scale for w in weights):
                return False
        # A combined output borrows the first product's plane (gate for SwiGLU).
        outputs = weights[:: epilogue.arity]
        widths = tuple(self.args[w].op.n for w in outputs)
        if isinstance(first, Dense):
            op = Dense.get_or_build(widths, first.k, first.packed, epilogue, **STRICT_CHECKS)
        else:
            op = type(first).get_or_build(widths, first.k, epilogue, **STRICT_CHECKS)
        self.groups[weights] = Group(
            op,
            tuple(m.operands[0] for m in matrices),
            outputs,
            matrices[0].act,
            matrices[0].encoder,
        )
        return True

    def kernels(self) -> list[tuple]:
        calls = [(prefill_gemm.compile_gemm, op, self.arch) for op in self.launches]
        calls.extend(
            (prefill_gemm.compile_activations, m.encoder, self.arch)
            for m in self.args.values()
            if m.encoder is not None
        )
        return list(dict.fromkeys(calls))

    def buffers(self, outputs: dict[modelopt.Projection, torch.Tensor]) -> Buffers:
        """Size scratch for the widest input each encoder can see."""
        widths: dict[Activations, int] = {}
        for weight, matrix in self.args.items():
            out = outputs[weight]
            if not (
                out.shape == (CAPACITY, matrix.op.n)
                and out.is_contiguous()
                and out.device == self.live.device
                and out.dtype == torch.bfloat16
                and out.data_ptr() % 16 == 0
            ):
                raise ValueError("invalid Glimmer projection destination")
            if (encoder := matrix.encoder) is not None:
                widths[encoder] = max(widths.get(encoder, 0), matrix.op.k)
        encoded = {}
        for encoder, width in widths.items():
            elements = CAPACITY * width
            empty = self.live.new_empty
            encoded[encoder] = (
                (
                    empty(elements // 4, dtype=torch.bfloat16),
                    empty(elements // 16, dtype=torch.uint8),
                )
                if encoder.native
                else empty(elements, dtype=torch.bfloat16)
            )
        return Buffers(outputs, encoded)

    def encode(self, x: torch.Tensor, matrix: Group, buffers: Buffers | None = None) -> Prepared:
        """Validate and prepare BF16 inputs or the (packed codes, scales) TMA views."""
        op = matrix.op
        if (
            x.device != self.live.device
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != op.k
            or not 0 < x.shape[0] <= CAPACITY
        ):
            raise ValueError(
                f"expected BF16 activations with up to {CAPACITY} rows of width {op.k}"
            )
        if not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError("expected contiguous 16-byte aligned BF16 activations")
        if matrix.encoder is None:
            return Prepared(x)
        if buffers is not None:
            scratch = buffers.encoded[matrix.encoder]
            if isinstance(scratch, tuple):
                codes, scales = scratch
                quantized = (
                    codes[: x.numel() // 4].view(CAPACITY, -1),
                    scales[: x.numel() // 16].view(CAPACITY, -1),
                )
            else:
                quantized = scratch[: x.numel()].view_as(x)
        elif matrix.encoder.native:
            quantized = (
                x.new_empty((len(x), op.k // 4)),
                x.new_empty((len(x), op.k // 16), dtype=torch.uint8),
            )
        else:
            quantized = torch.empty_like(x)
        prefill_gemm.compile_activations(matrix.encoder, self.arch)(
            x, matrix.act, self.live, quantized
        )
        return Prepared(quantized)

    def project(
        self, x: Prepared, group: Group, buffers: Buffers | None = None
    ) -> tuple[torch.Tensor, ...]:
        data = x.data[0] if isinstance(x.data, tuple) else x.data
        if buffers is None:
            out = tuple(data.new_empty((len(data), n)) for n in group.op.widths)
        else:
            out = tuple(buffers.outputs[w] for w in group.outputs)
            if len(data) != CAPACITY or any(data.data_ptr() == t.data_ptr() for t in out):
                raise ValueError("expected distinct capacity-shaped projection input and output")
        prefill_gemm.compile_gemm(group.op, self.arch)(
            x.data, group.operands, self.live, self.slots, out
        )
        return out

    def linear(
        self, x: torch.Tensor, weight: modelopt.Projection, *, buffers: Buffers | None = None
    ) -> torch.Tensor:
        matrix = self.args.get(weight)
        if matrix is None:
            return ref.linear(x, weight)
        return self.project(self.encode(x, matrix, buffers), matrix, buffers)[0]

    def attention_inputs(
        self, x: torch.Tensor, layer: ref.Layer, *, buffers: Buffers | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = layer.q, layer.k, layer.v, layer.gate
        if group := self.groups.get(weights):
            return self.project(self.encode(x, group, buffers), group, buffers)
        return tuple(self.linear(x, w, buffers=buffers) for w in weights)

    def mlp(
        self,
        x: torch.Tensor,
        layer: ref.Layer,
        *,
        swiglu: ref.Activation,
        buffers: Buffers | None = None,
    ) -> torch.Tensor:
        weights = layer.gate_proj, layer.up_proj
        if group := self.groups.get(weights):
            (hidden,) = self.project(self.encode(x, group, buffers), group, buffers)
        else:
            gate, up = (self.linear(x, w, buffers=buffers) for w in weights)
            hidden = swiglu(gate, up)
        return self.linear(hidden, layer.down_proj, buffers=buffers)
