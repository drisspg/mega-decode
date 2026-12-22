"""Top-16 shortlists of vocabulary rows, for the DFlash-2 selector (``draft_selector``).

A list covers a contiguous strip of the vocabulary. Its keys pack a BF16 score over the
word's offset in the strip, so one integer comparison orders scores and breaks ties by ID.
"""

from types import SimpleNamespace

import cutlass
import torch
from attn_gym.warpdrive import Local, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from .constants import STRICT_CHECKS
from .device import hardware
from .regmath import as_bits, load_frag

TOP_K = 16
MAX_LISTS = 320
STRIP = 1024  # Words per list of dense logits.


@cute.jit
def draft_key(value: BFloat16, offset: Int32) -> Int32:
    """Raw BF16 descending, then offset ascending. NaNs win and signed zeros tie."""
    bits = as_bits(Float32(value)) >> 16
    mag = bits & 0x7FFF
    ordered = cutlass.select_(bits < 0, -mag, mag)
    ordered = cutlass.select_(mag > 0x7F80, Int32(0x7FFF), ordered)
    return (ordered << 16) | (0xFFFF - offset)


@cute.jit
def warp_top16(keys: cute.Tensor, lane: Int32) -> Int32:
    """Return the lane-th largest key in lanes 0..15, consuming the warp's keys."""
    selected = Int32(-2147483648)
    for rank in cutlass.range(TOP_K, unroll=1):
        best = keys[0]
        for i in cutlass.range_constexpr(1, cute.size(keys)):
            best = cutlass.max(best, keys[i])
        winner = cute.arch.warp_redux_sync(best, "max")
        selected = cutlass.select_(rank == lane, winner, selected)
        # The low halves are unique, so this discards exactly one word even on ties.
        for i in cutlass.range_constexpr(cute.size(keys)):
            keys[i] = cutlass.select_(keys[i] == winner, Int32(-2147483648), keys[i])
    return selected


class DenseTopK(WarpSpecialized):
    """One warp per row and STRIP words of dense BF16 logits."""

    def __init__(self):
        pass

    def get_name(self) -> str:
        return "dense_top16"

    @role(warps=range(8))
    @cute.jit
    def select(self, p, *, me: Local):
        logits, ids, scores = p.tensors
        rows, lists, _ = ids.shape
        task = cute.arch.block_idx()[0] * me.warps + me.warp
        if task < rows * lists:
            row, strip = task // lists, task % lists
            start = strip * STRIP
            keys = cute.make_rmem_tensor(STRIP // 32, Int32)
            keys.fill(Int32(-2147483648))
            for i in cutlass.range_constexpr(STRIP // 256):
                offset = 256 * i + 8 * me.lane
                if start + offset < logits.shape[1]:
                    words = load_frag(logits[row, None], start + offset, 8)
                    for e in cutlass.range_constexpr(8):
                        keys[8 * i + e] = draft_key(words[e], offset + e)
            best = ~warp_top16(keys, me.lane) & 0xFFFF
            if me.lane < TOP_K:
                ids[row, strip, me.lane] = start + best
                scores[row, strip, me.lane] = logits[row, start + best]

    @cute.kernel
    def kernel(self, args):
        self.begin_roles()
        self.run_roles(SimpleNamespace(tensors=args))

    @cute.jit
    def __call__(self, logits, ids, scores, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((logits, ids, scores)).launch(
            **self.launch_config(grid=(cute.ceil_div(ids.shape[0] * ids.shape[1], 8), 1, 1)),
            stream=stream,
        )


@jit_cache
def compile_dense_topk(op: DenseTopK, gpu_arch: str):
    rows, lists = cute.sym_int(), cute.sym_int()
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (rows, cute.sym_int(divisibility=8))),
        make_fake_compact_tensor(Int32, (rows, lists, TOP_K), assumed_align=4),
        make_fake_compact_tensor(BFloat16, (rows, lists, TOP_K), assumed_align=2),
        gpu_arch=gpu_arch,
    )


def supports_dense(vocab: int) -> bool:
    """Whether every strip of a ``vocab``-word row fills its list."""
    return vocab % 8 == 0 and 0 < vocab <= STRIP * MAX_LISTS and (vocab - 1) % STRIP + 1 >= TOP_K


def dense_topk_kernel(device: torch.device) -> tuple:
    return compile_dense_topk, DenseTopK.get_or_build(**STRICT_CHECKS), hardware(device).gpu_arch


def dense_topk(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The selector's partials of BF16 logits [E, vocab]: (int32 IDs, scores) [E, lists, 16]."""
    rows, vocab = logits.shape
    assert supports_dense(vocab) and logits.dtype == torch.bfloat16
    assert logits.is_contiguous() and logits.data_ptr() % 16 == 0
    shape = (rows, -(-vocab // STRIP), TOP_K)
    out = logits.new_empty(shape, dtype=torch.int32), logits.new_empty(shape)
    compile_fn, op, arch = dense_topk_kernel(logits.device)
    compile_fn(op, arch)(logits, *out)
    return out
