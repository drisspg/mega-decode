"""GB10 prefill: routed BF16 products, optionally reading block-scaled FP8 weights."""

from types import SimpleNamespace

import cutlass
import torch
import torch.nn.functional as F
from attn_gym.warpdrive import Local, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import Float32, Int16, Int32, cute

from mega_decode.megakernel.act_quant import halves, pack_bf16x2
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.multi_gemv import mma_bf16
from mega_decode.megakernel.quant_gemv import e4m3x4_bf16x4
from mega_decode.qwen4 import ref

WARPS = 4
BLOCK = ref.FP8_BLOCK
N = BLOCK // WARPS
# At 4096 tokens (128 routed rows per expert on average), taller tiles
# amortize FP8 conversion without padding most of a short prompt's rows.
LONG_ROWS = 4096 * 8


class ExpertMM(WarpSpecialized):
    def __init__(self, e: int, n: int, k: int, fp8: bool, tall: bool, gather: bool):
        self.e, self.n, self.k, self.fp8 = e, n, k, fp8
        self.gather = gather
        self.m, self.group = (112, 16) if tall else (64, 32)

    def get_name(self) -> str:
        suffix = ("_long" if self.m == 112 else "") + ("_gather" if self.gather else "")
        return f"qwen4_expert_{self.e}_{self.n}_{self.k}_{'fp8' if self.fp8 else 'bf16'}{suffix}"

    @role(warps=range(WARPS))
    @cute.jit
    def project(self, p, *, me: Local):
        idx, block, _ = cute.arch.block_idx()
        # Schedule neighboring row tiles together to reuse the same weight columns.
        col = idx // self.group
        tile = block * self.group + idx % self.group
        # Expert e owns virtual tiles through ends[e] // self.m + e, inclusive.
        # Counting prior ends finds the owner even with empty experts.
        count = Int32(0)
        for base in cutlass.range_constexpr(0, self.e, 32):
            idx = base + me.lane
            if idx < self.e:
                count += Int32(p.ends[idx] // self.m + idx < tile)
        # Grid padding belongs to the last expert and fails start < end.
        expert = cutlass.min(self.e - 1, cute.arch.warp_redux_sync(count, "add"))
        begin = Int32(0)
        if expert > 0:
            begin = p.ends[expert - 1]
        end = p.ends[expert]
        start = begin + (tile - expert - begin // self.m) * self.m
        if start < end:
            column = (col * WARPS + me.warp) * N
            # Keep short expert tails from computing a full 112-row tile.
            if cutlass.const_expr(self.m == 112):
                if end - start <= 48:
                    self.multiply(p, me.lane, expert, start, end, column, 48)
                else:
                    self.multiply(p, me.lane, expert, start, end, column, self.m)
            else:
                self.multiply(p, me.lane, expert, start, end, column, self.m)

    @cute.jit
    def multiply(self, p, lane, e, start, end, col, m: cutlass.Constexpr):
        # Each warp computes 32 columns in m16n8k16 steps. Lane 4g+p owns
        # pair p of row g in each 8 x 8 fragment. Clamp only discarded rows.
        g = lane // 4
        pair = lane % 4
        acc = cute.make_rmem_tensor((m // 16, N // 8, 4), Float32)
        acc.fill(0.0)
        for t in cutlass.range(self.k // 16, unroll=4):
            k = t * 8 + pair
            x = []
            for r in cutlass.range_constexpr(m // 8):
                row = cutlass.min(start + g + r * 8, end - 1)
                # Gate/up reads each routed row from the original prompt, avoiding
                # a full top-k expansion. Down already receives expert-sorted rows.
                if cutlass.const_expr(self.gather):
                    row = p.source[row]
                x.append([p.x[row, k + h * 4] for h in range(2)])
            if cutlass.const_expr(self.fp8):
                scale = p.scale[e, col // BLOCK, t // (BLOCK // 16)]
            for j in cutlass.range_constexpr(N // 8):
                w = []
                for h in cutlass.range_constexpr(2):
                    word = p.w[e, col + g + j * 8, k + h * 4]
                    if cutlass.const_expr(self.fp8):
                        a, b = halves(e4m3x4_bf16x4(Int32(word))[0])
                        w.append(pack_bf16x2(a * scale, b * scale))
                    else:
                        w.append(word)
                for i in cutlass.range_constexpr(m // 16):
                    a = [x[2 * i + r][h] for h in range(2) for r in range(2)]
                    out = mma_bf16([acc[i, j, v] for v in range(4)], a, w)
                    for v in cutlass.range_constexpr(4):
                        acc[i, j, v] = out[v]
        for r in cutlass.range_constexpr(m // 8):
            row = start + g + r * 8
            if row < end:
                for j in cutlass.range_constexpr(N // 8):
                    p.y[row, col // 2 + 4 * j + pair] = pack_bf16x2(
                        acc[r // 2, j, 2 * (r % 2)], acc[r // 2, j, 2 * (r % 2) + 1]
                    )

    @cute.kernel
    def kernel(self, x, w, scale, ends, y, source):
        self.begin_roles()
        args = SimpleNamespace(x=x, w=w, scale=scale, ends=ends, y=y, source=source)
        self.run_roles(args, entry_sync=False)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        scale: cute.Tensor | None,
        ends: cute.Tensor,
        y: cute.Tensor,
        source: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        grid = (
            self.n // (N * WARPS) * self.group,
            cute.ceil_div(y.shape[0] // self.m + self.e, self.group),
            1,
        )
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(x, w, scale, ends, y, source).launch(
            **self.launch_config(grid=grid), stream=stream
        )


@jit_cache
def compile_expert_mm(op: ExpertMM, gpu_arch: str):
    m = cute.sym_int()
    tokens = cute.sym_int() if op.gather else m
    e, n, k = op.e, op.n, op.k
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(Int32, (tokens, k // 2), assumed_align=4),
        make_fake_compact_tensor(
            Int16 if op.fp8 else Int32, (e, n, k // 2), assumed_align=2 if op.fp8 else 4
        ),
        make_fake_compact_tensor(Float32, (e, n // BLOCK, k // BLOCK), assumed_align=4)
        if op.fp8
        else None,
        make_fake_compact_tensor(Int32, (e,), assumed_align=4),
        make_fake_compact_tensor(Int32, (m, n // 2), assumed_align=4),
        make_fake_compact_tensor(Int32, (m,), assumed_align=4) if op.gather else None,
        gpu_arch=gpu_arch,
    )


def kernels(moe, arch: str) -> list[tuple]:
    """Compile both projection sizes, including the tile that short warmup misses."""
    calls = []
    for weight, scale, gather in (
        (moe.gate_up, moe.gate_up_scale, True),
        (moe.down, moe.down_scale, False),
    ):
        e, n, k = weight.shape
        fp8 = scale is not None
        if e > 256 or n % BLOCK or k % 16:
            continue
        for tall in (False, True) if fp8 and e == 256 else (False,):
            op = ExpertMM.get_or_build(e, n, k, fp8, tall, gather)
            calls.append((compile_expert_mm, op, arch))
    return calls


def _pairs(tensor: torch.Tensor) -> torch.Tensor:
    # A contiguous slice can still start in the middle of a packed pair.
    tensor = tensor.contiguous()
    if tensor.storage_offset() % 2:
        tensor = tensor.clone()
    return tensor.view(torch.int16 if tensor.element_size() == 1 else torch.int32)


def grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    offsets: torch.Tensor,
    source: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply x[source] (or x) in expert order. The router supplies valid row indices
    and nondecreasing offsets ending at the number of routed rows."""
    expected = torch.bfloat16 if scale is None else torch.float8_e4m3fn
    if x.dtype != torch.bfloat16 or weight.dtype != expected:
        raise ValueError("expected BF16 activations and BF16 or scaled E4M3 expert weights")
    if offsets.dtype != torch.int32 or (scale is not None and scale.dtype != torch.float32):
        raise ValueError("expected int32 expert offsets and FP32 scales")
    if source is not None and (
        source.ndim != 1 or source.dtype != torch.int32 or source.device != x.device
    ):
        raise ValueError("expected int32 source rows on the input device")
    experts, n, k = weight.shape
    # One K=16 MMA per step preserves the BF16 reduction order after FP8 unpacking.
    # A column tile spans exactly one quantization block.
    bn, bk = ref.FP8_BLOCK, 16
    if x.ndim != 2 or x.shape[1] != k or offsets.shape != (experts,) or not experts:
        raise ValueError("expected one end offset per expert and matching input widths")
    rows = len(x) if source is None else source.numel()
    if scale is not None and (n % bn or k % bn or scale.shape != (experts, n // bn, k // bn)):
        raise ValueError("expected one scale per expert weight block")
    if experts > 256 or n % bn or k % bk or max(weight.numel(), x.numel(), rows * n) >= 2**32:
        if source is not None:
            x = x[source]
        matrix = ref.expert_matrix(weight, scale)
        return F.grouped_mm(x, matrix.transpose(1, 2), offs=offsets)
    y = x.new_empty((rows, n))
    if not y.numel():
        return y
    tall = scale is not None and experts == 256 and rows >= LONG_ROWS
    op = ExpertMM.get_or_build(experts, n, k, scale is not None, tall, source is not None)
    fn = compile_expert_mm(op, hardware(x.device).gpu_arch)
    fn(
        _pairs(x),
        _pairs(weight),
        None if scale is None else scale.contiguous(),
        offsets.contiguous(),
        y.view(torch.int32),
        None if source is None else source.contiguous(),
    )
    return y
