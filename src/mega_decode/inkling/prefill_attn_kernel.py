"""Inkling prefill FlashAttention, with the sink folded into each row's online softmax.

Four warps share 64-key K/V tiles. Each warp keeps 16 rows of Q in registers, computes
(16, 128) @ (128, 64) scores, then accumulates (16, 64) @ (64, 128) into its fp32 output.
The two products use warp MMA on both SM100 and SM121. Lane (g, c) owns rows g and g + 8,
columns 2c and 2c + 1 of each 8-column strip, so four lanes reduce a row and pairs of
adjacent score strips become the A registers for the second product without a shuffle.
"""

import cutlass
import torch
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    jit_cache,
    make_fake_compact_tensor,
    make_fake_strided_tensor,
)
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.memory import SmemAllocator

from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.constants import HEAD_DIM, LOG2E
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.flash_tile import (
    softmax_row,
    stage_rows,
    tile_accumulate,
    tile_layout,
    tile_matrix,
    tile_scores,
)

TILE = 64
THREADS = TILE // 16 * 32
NAME = "inkling_prefill_attention"


@cute.jit
def _softmax(scores, rel, rows, prefix, kb, full, c, maximum, total, out):
    """Update the two rows' statistics and rescale their accumulators, all in fp32."""
    probs = cute.make_rmem_tensor((TILE // 16, 4), Int32)
    for h in cutlass.range_constexpr(2):
        row = rows[h]
        distance = row + prefix - kb - 2 * c
        logits = cute.make_rmem_tensor((2, TILE // 8), Float32)
        for n in cutlass.range_constexpr(TILE // 8):
            for j in cutlass.range_constexpr(2):
                logits[j, n] = scores[n][2 * h + j] * (HEAD_DIM**-0.5)
        # A full-attention tile entirely older than the extent needs neither bias nor mask.
        if (full == 0) | (distance < rel.shape[1] + TILE - 1):
            for n in cutlass.range_constexpr(TILE // 8):
                for j in cutlass.range_constexpr(2):
                    d = distance - 8 * n - j
                    bias = cutlass.select_((d >= 0) & (full != 0), Float32(0.0), -Float32.inf)
                    if (d >= 0) & (d < rel.shape[1]):
                        bias = Float32(rel[row, d])
                    logits[j, n] += bias
        softmax_row(logits, h, maximum, total, out, probs, prescale=LOG2E)
    return probs


@cute.kernel
def _attention(q, keys, values, rel, sinks, full, result):
    tile, head, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    warp, lane = tid // 32, tid % 32
    q0 = tile * TILE
    count = q.shape[1]
    prefix = keys.shape[1] - count
    kv = head // (q.shape[0] // keys.shape[0])
    start = Int32(0)
    if full == 0:
        start = cutlass.max(q0 + prefix - rel.shape[2] + 1, Int32(0))
    end = cutlass.min(q0 + TILE, count) + prefix

    smem = SmemAllocator()
    layout = tile_layout(TILE)
    sk = smem.allocate_tensor(BFloat16, layout, byte_alignment=16)
    sv = smem.allocate_tensor(BFloat16, layout, byte_alignment=16)
    # Q borrows V's buffer once. Wait for Q, leaving K in flight.
    stage_rows(q[head, None, None], sv, q0, count, tid, THREADS)
    cute.arch.cp_async_commit_group()
    stage_rows(keys[kv, None, None], sk, start, end, tid, THREADS)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(1)
    cute.arch.sync_threads()
    qa = [tile_matrix(sv, 16 * warp, 16 * k, lane, False) for k in range(HEAD_DIM // 16)]
    row0 = q0 + 16 * warp + lane // 4
    rows = [cutlass.min(row0 + 8 * h, count - 1) for h in range(2)]
    # Start with the zero-valued sink as the sole key, in the same log2 units as scores.
    maximum = cute.make_rmem_tensor((2,), Float32)
    total = cute.make_rmem_tensor((2,), Float32)
    out = cute.make_rmem_tensor((HEAD_DIM // 8, 4), Float32)
    for h in cutlass.range_constexpr(2):
        maximum[h] = Float32(sinks[head, rows[h], 0]) * LOG2E
    total.fill(1.0)
    out.fill(0.0)
    for kb in cutlass.range(start, end, TILE, unroll=1):
        # Each barrier both publishes one operand and retires readers of the other.
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        stage_rows(values[kv, None, None], sv, kb, end, tid, THREADS)
        cute.arch.cp_async_commit_group()
        scores = tile_scores(qa, sk, lane)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if kb + TILE < end:
            stage_rows(keys[kv, None, None], sk, kb + TILE, end, tid, THREADS)
            cute.arch.cp_async_commit_group()
        probs = _softmax(
            scores, rel[head, None, None], rows, prefix, kb, full, lane % 4, maximum, total, out
        )
        tile_accumulate(probs, sv, out, lane)

    for h in cutlass.range_constexpr(2):
        row = row0 + 8 * h
        if row < count:
            words = cute.recast_tensor(result[row, head, None], Int32)
            inv = Float32(1.0) / total[h]
            for n in cutlass.range_constexpr(HEAD_DIM // 8):
                words[4 * n + lane % 4] = pack_bf16x2(out[n, 2 * h] * inv, out[n, 2 * h + 1] * inv)


@cute.jit
def _launch(q, keys, values, rel, sinks, full: Int32, result, stream: cuda.CUstream):
    _attention.set_name_prefix(NAME)
    _attention(q, keys, values, rel, sinks, full, result).launch(
        grid=(cute.ceil_div(q.shape[1], TILE), q.shape[0], 1), block=(THREADS, 1, 1), stream=stream
    )


@jit_cache
def compile_attention(gpu_arch: str):
    heads, count, kv, length, extent = (cute.sym_int() for _ in range(5))
    return compile_tvm_ffi(
        _launch,
        make_fake_strided_tensor(BFloat16, (heads, count, HEAD_DIM)),
        make_fake_strided_tensor(BFloat16, (kv, length, HEAD_DIM)),
        make_fake_strided_tensor(BFloat16, (kv, length, HEAD_DIM)),
        make_fake_strided_tensor(BFloat16, (heads, count, extent)),
        make_fake_strided_tensor(BFloat16, (heads, count, 1), contiguous_dim=None),
        Int32(0),
        make_fake_compact_tensor(BFloat16, (count, heads, HEAD_DIM)),
        gpu_arch=gpu_arch,
        name=NAME,
    )


def prefill_attend(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    full: bool,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """Attend to a host-sliced prefix and chunk, with one cached kernel per GPU architecture."""
    if positions is not None:
        raise ValueError("prefill_attend requires a host start position for prefill")
    heads, count, dim = q.shape
    if dim != HEAD_DIM:
        raise ValueError(f"prefill_attend requires head_dim={HEAD_DIM}, got {dim}")
    if not 1 <= count <= keys.shape[1] or not keys.shape[0] or heads % keys.shape[0]:
        raise ValueError("prefill_attend requires KV_LEN >= Q >= 1 and H divisible by KV heads")
    # Return a view so ref.attention's transpose and flatten need no copy.
    result = q.new_empty((count, heads, dim))
    # compile_tvm_ffi passes the current PyTorch stream through the TVM-FFI environment.
    kernel = compile_attention(hardware(q.device).gpu_arch)
    kernel(q, keys, values, rel_logits, sinks, int(full), result)
    return result.transpose(0, 1)
