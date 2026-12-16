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
from cutlass.cute.nvgpu.cpasync import CopyG2SOp
from cutlass.memory import SmemAllocator

from mega_decode.megakernel.act_quant import pack_bf16x2
from mega_decode.megakernel.constants import HEAD_DIM, LOG2E
from mega_decode.megakernel.launch import device_gpu_arch
from mega_decode.megakernel.multi_gemv import ldmatrix_x4, mma_bf16
from mega_decode.megakernel.regmath import group_reduce, group_sum

TILE = 64
THREADS = TILE // 16 * 32
NAME = "inkling_prefill_attention"


@cute.jit
def _stage(src, dst, first, end, tid):
    """Replicate the last valid row: zero probabilities don't neutralize NaN padding in V."""
    atom = cute.make_copy_atom(CopyG2SOp(), BFloat16, num_bits_per_copy=128)
    chunks = HEAD_DIM // 8
    for i in cutlass.range(TILE * chunks // THREADS, unroll=4):
        row = i * (THREADS // chunks) + tid // chunks
        col = tid % chunks
        src_row = src[cutlass.min(first + row, end - 1), None]
        vec = cute.local_tile(src_row, (8,), (col,))
        # XOR 16-byte chunks with row % 8 so ldmatrix hits distinct bank groups.
        dest = dst[None, col ^ (row & 7), row]
        if (vec.iterator.toint() & 15) == 0:
            cute.copy(atom, cute.make_tensor(vec.iterator.align(16), vec.layout), dest)
        else:
            cute.autovec_copy(vec, dest)
    cute.arch.cp_async_commit_group()


@cute.jit
def _matrix(tile, row, col, lane, trans: cutlass.Constexpr):
    """Four 8x8 quadrants of a 16x16 matrix, top/bottom of the left then right half."""
    r = row + lane % 16
    c = col // 8 + lane // 16
    return ldmatrix_x4(tile[None, c ^ (lane & 7), r], trans)


@cute.jit
def _scores(q, keys, lane):
    scores = [[Float32(0.0)] * 4 for _ in range(TILE // 8)]
    for k in cutlass.range_constexpr(HEAD_DIM // 16):
        a = [q[k][j] for j in range(4)]
        for n in cutlass.range_constexpr(TILE // 16):
            b = _matrix(keys, 16 * n, 16 * k, lane, False)
            for j in cutlass.range_constexpr(2):
                scores[2 * n + j] = mma_bf16(scores[2 * n + j], a, (b[j], b[j + 2]))
    return scores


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
        mx = maximum[h]
        for n in cutlass.range_constexpr(TILE // 8):
            for j in cutlass.range_constexpr(2):
                logits[j, n] *= LOG2E
                mx = cute.arch.fmax(mx, logits[j, n])
        mx = group_reduce(cute.arch.fmax, mx, 4)
        alpha = cute.math.exp2(maximum[h] - mx)
        part = Float32(0.0)
        for n in cutlass.range_constexpr(TILE // 8):
            p0 = cute.math.exp2(logits[0, n] - mx)
            p1 = cute.math.exp2(logits[1, n] - mx)
            probs[n // 2, 2 * (n % 2) + h] = pack_bf16x2(p0, p1)
            part = part + (p0 + p1)
        maximum[h] = mx
        total[h] = total[h] * alpha + group_sum(part, 4)
        for n in cutlass.range_constexpr(HEAD_DIM // 8):
            for j in cutlass.range_constexpr(2):
                out[n, 2 * h + j] *= alpha
    return probs


@cute.jit
def _accumulate(probs, values, out, lane):
    for k in cutlass.range_constexpr(TILE // 16):
        a = [probs[k, j] for j in range(4)]
        for n in cutlass.range_constexpr(HEAD_DIM // 16):
            b = _matrix(values, 16 * k, 16 * n, lane, True)
            for j in cutlass.range_constexpr(2):
                acc = [out[2 * n + j, e] for e in range(4)]
                acc = mma_bf16(acc, a, (b[2 * j], b[2 * j + 1]))
                for e in cutlass.range_constexpr(4):
                    out[2 * n + j, e] = acc[e]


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
    layout = cute.make_layout((8, HEAD_DIM // 8, TILE))
    sk = smem.allocate_tensor(BFloat16, layout, byte_alignment=16)
    sv = smem.allocate_tensor(BFloat16, layout, byte_alignment=16)
    # Q borrows V's buffer once. Wait for Q, leaving K in flight.
    _stage(q[head, None, None], sv, q0, count, tid)
    _stage(keys[kv, None, None], sk, start, end, tid)
    cute.arch.cp_async_wait_group(1)
    cute.arch.sync_threads()
    qa = [_matrix(sv, 16 * warp, 16 * k, lane, False) for k in range(HEAD_DIM // 16)]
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
        _stage(values[kv, None, None], sv, kb, end, tid)
        scores = _scores(qa, sk, lane)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if kb + TILE < end:
            _stage(keys[kv, None, None], sk, kb + TILE, end, tid)
        probs = _softmax(
            scores, rel[head, None, None], rows, prefix, kb, full, lane % 4, maximum, total, out
        )
        _accumulate(probs, sv, out, lane)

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
    kernel = compile_attention(device_gpu_arch(q.device))
    kernel(q, keys, values, rel_logits, sinks, int(full), result)
    return result.transpose(0, 1)
