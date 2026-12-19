"""Glimmer's SM100 NVFP4 vocabulary projection for a full DFlash block.

A CTA streams consecutive 128-word tiles. Four warpgroups share each
K512 stage, expanding one K128 panel each into BF16 tensor memory.
The MMA warp computes W[128,6656] @ X[N,6656].T in ascending K, with
FP32 accumulation. Each epilogue lane owns one word across all N tokens.
For greedy verification, reduce scores in registers rather than writing
202,048 logits per token. Target sampling stores BF16 logits. The DFlash
selector instead needs only the best 16 raw scores in each CTA's strip.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import cutlass
import cutlass.utils.blackwell_helpers as sm100
import torch
from attn_gym.warpdrive import (
    Consumer,
    Instance,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    RoleConfig,
    Sharing,
    SmemPlan,
    StageView,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from mega_decode.glimmer import heads, ref
from mega_decode.glimmer.dims import H
from mega_decode.glimmer.modelopt import NVFP4, VOCAB
from mega_decode.megakernel.constants import EVICT_FIRST, STRICT_CHECKS
from mega_decode.megakernel.device import B200_SMS, hardware
from mega_decode.megakernel.quant_gemv import nvfp4_k64
from mega_decode.megakernel.regmath import as_bits, load_frag
from mega_decode.megakernel.ring import tma_atom, tma_partition

M, T, K = 128, 16, 128
TOP_K = 16
MAX_LISTS = 320
DECODE_GROUPS = [range(i, i + 4) for i in (8, 12, 16, 20)]
TILES = (VOCAB + M - 1) // M
STEPS = H // K
assert STEPS % 4 == 0
CODES = (M, 2 * K // 4)  # Four codes per BF16 storage element.
SCALES = (M, 4 * K // 16)  # One 32-byte row covers both K256 code panels.


def _code_layout(*stages):
    # Two groups share each SW128 row, one 64-byte half per group.
    shape = (*CODES, *stages)
    layout = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)


@dataclass(frozen=True)
class Params:
    start: Int32
    end: Int32
    codes: tuple
    scales: tuple
    b_atom: cute.CopyAtom
    b_tiles: cute.Tensor
    b_dest: StageView
    b_frag: StageView
    mma: cute.TiledMma
    acc: cute.Tensor
    acc_layout: cute.Layout
    scale: cute.Tensor
    keys: cute.Tensor
    out: cute.Tensor | tuple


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


class HeadKernel(WarpSpecialized):
    def __init__(self, ctas: int, greedy: bool, topk: bool = False, rows: int = T):
        self.ctas, self.greedy, self.topk = ctas, greedy, topk
        assert rows in (T, 2 * T, 4 * T)
        self.rows = rows
        self.tile = (M, rows, K)
        self.capacity = rows // T * (T - 1)
        if greedy and rows > T:
            # Each lane now keeps one running winner per row beside the FP32 tile.
            self.roles = {
                "finish": RoleConfig(warps=range(4), regs=168),
                "decode": RoleConfig(warps=DECODE_GROUPS, regs=64, shared_body=True),
            }
        elif rows == 4 * T:
            # The epilogue holds 64 FP32 accumulators before conversion.
            self.roles = {
                "finish": RoleConfig(warps=range(4), regs=104),
                "decode": RoleConfig(warps=DECODE_GROUPS, regs=80, shared_body=True),
            }
        assert (TILES + ctas - 1) // ctas * M <= 65536  # 16-bit local word indices
        self.smem_plan = SmemPlan()
        codes = self.smem_plan.buffer("Codes", BFloat16, align=1024)
        scales = self.smem_plan.buffer("Scales", Uint8, align=128)
        b = self.smem_plan.buffer("B", BFloat16, align=1024)
        # Without a shared score strip the larger target heads can keep four
        # 36 KiB raw stages beside up to 80 KiB of activation tiles.
        raw_stages, b_stages = (5, 8) if rows == T else (4, min(8, (80 << 10) // (rows * K * 2)))
        if topk:
            # Larger N shares each weight pass but needs room for more activations
            # and scores. At N=64, two waves keep the strip at <=6 tiles: 72 KiB
            # raw + 64 KiB B + 90 KiB scores + 1 KiB overhead = 227 KiB.
            assert not greedy and B200_SMS * (2 if rows == 4 * T else 1) <= ctas <= MAX_LISTS
            raw_stages, b_stages = {T: (4, 8), 2 * T: (3, 4), 4 * T: (2, 4)}[rows]
            self.strip = (TILES + ctas - 1) // ctas * M
            self.smem_plan.buffer("Scores", BFloat16, align=16)
            self.ready = NamedBarrier(threads=5 * M)
        self.raw = Ring(
            raw_stages,
            Tma(M * (2 * CODES[1] * 2 + SCALES[1])),
            Warps,
            buffer={"Codes": codes, "Scales": scales},
        )
        self.decoded = Ring(
            4, Warps, Umma, producer_sharing=Sharing.ROUND_ROBIN, commit_fence="tmem_store"
        )
        self.b = Ring(b_stages, Tma(rows * K * 2), Umma, buffer={"B": b})
        self.acc = Ring(2, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = (
            TmemPlan().region("Decoded", K // 2, self.decoded.n).region("Acc", rows, self.acc.n)
        )

    def get_name(self) -> str:
        mode = "top16" if self.topk else "argmax" if self.greedy else "logits"
        suffix = f"_n{self.rows}" if self.rows != T else ""
        return f"glimmer_head_w4a16_{mode}_{self.ctas}{suffix}"

    @role(warps=4, regs=56)
    @cute.jit
    def load_weights(self, p: Params, *, raw: Producer):
        wa, wt = p.codes
        sa, st = p.scales
        for tile in cutlass.range(p.start, p.end, unroll=1):
            for k in cutlass.range(STEPS // self.decoded.n, unroll=1):
                with raw.produce() as h:
                    wd, wg = tma_partition(wa, h.data["Codes"], wt, CODES)
                    sd, sg = tma_partition(sa, h.data["Scales"], st, SCALES)
                    for j in cutlass.range_constexpr(2):
                        cute.copy(
                            wa,
                            wg[None, tile, 2 * k + j],
                            wd[None, j],
                            tma_bar_ptr=h.barrier,
                            cache_policy=Int64(EVICT_FIRST),
                        )
                    cute.copy(sa, sg[None, tile, k], sd, tma_bar_ptr=h.barrier)
        return raw

    @role(warps=5, regs=56)
    @cute.jit
    def load_activations(self, p: Params, *, b: Producer):
        b = b.views(B=p.b_dest)
        for tile in cutlass.range(p.start, p.end, unroll=1):
            for k in cutlass.range(STEPS, unroll=1):
                with b.produce() as h:
                    cute.copy(p.b_atom, p.b_tiles[None, 0, k], h.view("B"), tma_bar_ptr=h.barrier)
        return b

    @role(warps=DECODE_GROUPS, regs=88, shared_body=True)
    @cute.jit
    def decode(
        self,
        p: Params,
        *,
        raw: Consumer,
        decoded: Producer,
        me: Local,
        group: Instance,
        tmem: Tmem,
    ):
        # A K128 panel fills 64 TMEM columns with two 32-column stores.
        layout = cute.make_layout(
            (M, K // 4, 2, self.decoded.n), stride=(1 << 16, 1, K // 4, K // 2)
        )
        target = cute.make_tensor(tmem.ptr("Decoded"), layout)
        store = tcgen05.St32x32bOp(tcgen05.Repetition.x32, tcgen05.Unpack.NONE)
        copy = tcgen05.make_tmem_copy(
            cute.make_copy_atom(store, Float32), target[None, None, 0, 0]
        )
        part = copy.get_slice(me.tid)
        shape = part.partition_S(cute.make_identity_tensor((M, K // 4))).shape
        # Each group owns one K128 quarter and the corresponding decoded slot.
        count = (p.end - p.start) * (STEPS // self.decoded.n)
        for j in cutlass.range(count, unroll=1):
            with raw.consume() as packed, decoded.produce() as ready:
                row = packed.data["Codes"][me.tid, None, group // 2]
                panel = cute.local_tile(row, (K // 4,), (group % 2,))
                scales = cute.recast_tensor(packed.data["Scales"][me.tid, None], Int32)
                for side in cutlass.range_constexpr(2):
                    words = [
                        cute.recast_tensor(load_frag(panel, side * 16 + offset, 8), Int32)
                        for offset in (0, 8)
                    ]
                    sf = scales[2 * group + side]
                    regs = nvfp4_k64(words, sf, shape)
                    dst = target[None, None, side, ready.index]
                    cute.copy(copy, cute.recast_tensor(regs, Float32), part.partition_D(dst))
        if cutlass.const_expr(self.topk):
            # Once the last decoded tile is committed the sixteen decoder
            # warps are free to select in parallel, one warp per draft row.
            self.ready.sync()
            self.select(p, me, group * 4 + me.warp)
        return raw, decoded

    @role(warps=6, regs=56)
    @cute.jit
    def mma(self, p: Params, *, decoded: Consumer, b: Consumer, acc: Producer, tmem: Tmem):
        # make_fragment_A places the BF16 operand at column zero, the first
        # region in the TMEM plan. Each column holds two BF16 weights.
        shape = p.mma.partition_shape_A((M, K))
        weights = p.mma.make_fragment_A(
            cute.make_tensor(tmem.base, cute.make_layout(cute.append(shape, self.decoded.n)))
        )
        accs = cute.make_tensor(tmem.ptr("Acc"), p.acc_layout)
        b = b.views(B=p.b_frag)
        for tile in cutlass.range(p.start, p.end, unroll=1):
            with acc.produce() as h:
                dst = accs[None, None, None, h.index]
                for k in cutlass.range(STEPS, unroll=1):
                    with decoded.consume() as a, b.consume() as x:
                        for d in cutlass.range_constexpr(K // 16):
                            issue = p.mma.with_()
                            issue.set(tcgen05.Field.ACCUMULATE, (k != 0) | (d != 0))
                            cute.gemm(
                                issue,
                                dst,
                                weights[None, None, d, a.index],
                                x.view("B", None, None, d),
                                dst,
                            )
        return decoded, b, acc

    @cute.jit
    def select(self, p: Params, me: Local, warp):
        ids, scores = p.out
        local = self.buffer("Scores")
        start = p.start * M
        count = cutlass.min(p.end * M, Int32(VOCAB)) - start
        cta = cute.arch.block_idx()[0]
        # One warp per row, with one key per word held across all 16 rounds.
        for row in cutlass.range(warp, ids.shape[0], 16, unroll=1):
            keys = cute.make_rmem_tensor(self.strip // 32, Int32)
            for i in cutlass.range_constexpr(self.strip // 32):
                offset = me.lane + 32 * i
                key = Int32(-2147483648)
                if offset < count:
                    key = draft_key(local[offset, row], offset)
                keys[i] = key
            selected = ~warp_top16(keys, me.lane) & 0xFFFF
            if me.lane < TOP_K:
                ids[row, cta, me.lane] = start + selected
                scores[row, cta, me.lane] = local[selected, row]

    @role(warps=range(4), regs=72)
    @cute.jit
    def finish(self, p: Params, *, acc: Consumer, tmem: Tmem, me: Local):
        load = tcgen05.Ld32x32bOp(tcgen05.Repetition.x16)
        part = tcgen05.make_tmem_copy(cute.make_copy_atom(load, Float32), p.acc).get_slice(me.tid)
        accs = cute.make_tensor(tmem.ptr("Acc"), p.acc_layout)
        shape = part.partition_D(cute.make_identity_tensor(p.acc.shape)).shape
        best = cute.make_rmem_tensor(self.rows if self.greedy else T, Int32)
        best.fill(Int32(-2147483648))
        scale = p.scale[0]
        local = self.buffer("Scores") if cutlass.const_expr(self.topk) else None
        for tile in cutlass.range(p.start, p.end, unroll=1):
            with acc.consume() as h:
                src = part.partition_S(accs[None, None, None, h.index])
                values = cute.make_rmem_tensor(shape, Float32)
                cute.copy(part, src, values)
            word = tile * M + me.tid
            if word < VOCAB:
                raw = cute.make_rmem_tensor(shape, BFloat16)
                raw.store((values.load() * scale).to(BFloat16))
                if cutlass.const_expr(self.greedy):
                    bits = cute.recast_tensor(raw, Uint16)
                    offset = word - p.start * M
                    for i in cutlass.range_constexpr(self.rows):
                        key = p.keys[Int32(bits[i])] - offset
                        best[i] = cutlass.max(best[i], key)
                elif cutlass.const_expr(self.topk):
                    for i in cutlass.range_constexpr(self.capacity):
                        local[word - p.start * M, i] = raw[i]
                else:
                    for i in cutlass.range_constexpr(self.rows):
                        p.out[i, word] = raw[i]
        if cutlass.const_expr(self.topk):
            self.ready.sync()
        if cutlass.const_expr(self.greedy):
            warp = me.warp
            for i in cutlass.range_constexpr(self.rows):
                winner = cute.arch.warp_redux_sync(best[i], "max")
                if me.lane == 0:
                    p.out[i, cute.arch.block_idx()[0], warp] = winner
        return acc

    @cute.kernel
    def kernel(self, mma, codes, scales, b_atom, bx, b_layout, scale, keys, out):
        layouts = {
            "Codes": _code_layout(2, self.raw.n),
            "Scales": cute.make_ordered_layout((*SCALES, self.raw.n), order=(1, 0, 2)),
            "B": b_layout,
        }
        if cutlass.const_expr(self.topk):
            layouts["Scores"] = cute.make_layout((self.strip, self.capacity))
        self.begin_roles(layouts=layouts)
        b = self.buffer("B")
        g = cute.local_tile(bx, self.tile, (None, None, None), proj=(None, 1, 1))
        bd, bg = tma_partition_tiles(b_atom, b, mma.get_slice(0).partition_B(g))
        shape = mma.partition_shape_C((M, self.rows))
        cta = cute.arch.block_idx()[0]
        self.run_roles(
            Params(
                cta * TILES // self.ctas,
                (cta + 1) * TILES // self.ctas,
                codes,
                scales,
                b_atom,
                bg,
                StageView(bd, axis=1),
                StageView(mma.make_fragment_B(b), axis=3),
                mma,
                mma.make_fragment_C(shape),
                mma.make_fragment_C(cute.append(shape, self.acc.n)).layout,
                scale,
                keys,
                out,
            )
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        scales: cute.Tensor,
        scale: cute.Tensor,
        keys: cute.Tensor,
        out: cute.Tensor | tuple,
        stream: cuda.CUstream,
    ):
        mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BFloat16,
                Float32,
                (M, self.rows, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        b_layout = sm100.make_smem_layout_b(mma, self.tile, BFloat16, self.b.n)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        b_atom, bx = cute.nvgpu.make_tiled_tma_atom_B(
            op, x, cute.select(b_layout, mode=[0, 1, 2]), self.tile, mma
        )
        codes = cpasync.make_tiled_tma_atom(op, w, _code_layout(), CODES)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            mma, codes, tma_atom(scales, SCALES), b_atom, bx, b_layout, scale, keys, out
        ).launch(
            **self.launch_config(grid=(self.ctas, 1, 1)),
            stream=stream,
        )


@jit_cache
def compile_head(op: HeadKernel, gpu_arch: str):
    rows = cute.sym_int()
    if op.topk:
        shape = (rows, op.ctas, TOP_K)
        out = (make_fake_compact_tensor(Int32, shape), make_fake_compact_tensor(BFloat16, shape))
    elif op.greedy:
        out = make_fake_compact_tensor(Int32, (op.rows, op.ctas, 4))
    else:
        out = make_fake_compact_tensor(BFloat16, (op.rows, VOCAB))
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (rows, H)),
        make_fake_compact_tensor(BFloat16, (VOCAB, H // 4)),
        make_fake_compact_tensor(Uint8, (VOCAB, H // 16)),
        make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        make_fake_compact_tensor(Int32, (65536,)),
        out,
        gpu_arch=gpu_arch,
    )


def greedy_keys(config: ref.MuseGlimmerTextConfig | None, device: torch.device) -> torch.Tensor:
    """Order all BF16 encodings by draft score or the target's four softcap roundings."""
    # Use the sampling kernel's own tanh, not the host's. Only pack keys on
    # the CPU: CUDA tensor ops for this 256 KiB table cost ~20 s of ATen
    # module loading and JIT on a GB300 with an empty driver cache.
    scores = torch.arange(65536, device="cpu").short().view(torch.bfloat16)
    if config is not None:
        assert device.type == "cuda"
        capped = heads.softcap(
            scores.to(device), config.output_multiplier, config.final_logit_softcapping
        )
        scores = capped.cpu().bfloat16()
    bits = scores.view(torch.int16).int()
    ordered = torch.where(bits < 0, -(bits & 0x7FFF), bits)
    # NaNs win, +/-0 tie. The low half counts down from 65535 so earlier
    # words win a tie within the CTA's contiguous slice of the vocabulary.
    keys = (ordered.masked_fill_(scores.isnan(), 0x7FFF) << 16) | 0xFFFF
    return keys.to(device)


def _winners(partials: torch.Tensor) -> torch.Tensor:
    """PyTorch oracle: take each CTA's best word, then the first CTA with the best score."""
    keys = partials.amax(-1)
    tiles = (keys >> 16).argmax(-1, keepdim=True)
    offsets = ~keys.gather(1, tiles) & 0xFFFF
    return (tiles * TILES // keys.shape[-1] * M + offsets).flatten()


class WinnerKernel(WarpSpecialized):
    """One warp per token merges the head's strips. The first warp then commits
    the longest matching prefix and its bonus in the same CTA.
    """

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("Verified", Int32)
        self.sync = NamedBarrier(threads=T * 32)

    def get_name(self) -> str:
        return "glimmer_winners_accept"

    @role(warps=range(T))
    @cute.jit
    def merge(self, p, *, me: Local):
        partials, ids, state = p.tensors
        row, lane = me.warp, me.lane
        ctas = partials.shape[1]
        best, offset = Int32(-2147483648), Int32(0)
        for cta in cutlass.range(lane, ctas, 32, unroll=5):
            keys = load_frag(partials[row, cta, None], 0, 4)
            key = cutlass.max(cutlass.max(keys[0], keys[1]), cutlass.max(keys[2], keys[3]))
            # The local offset breaks ties *within* a strip. Between strips
            # the earliest CTA wins, even if its local offset is larger.
            candidate = (key & -65536) | (65535 - cta)
            offset = cutlass.select_(candidate > best, ~key & 65535, offset)
            best = cutlass.max(best, candidate)
        winner = cute.arch.warp_redux_sync(best, "max")
        word = (~winner & 65535) * TILES // ctas * M + offset
        verified = self.buffer("Verified")
        if best == winner:
            ids[row] = Int64(word)
            verified[row] = word
        self.sync.sync()
        if row == 0:
            drafts, token, pos, count, last = state
            mismatch = Int32(T - 1)
            if lane < T - 1:
                mismatch = cutlass.select_(drafts[lane] != verified[lane], lane, mismatch)
            accepted = cute.arch.warp_redux_sync(mismatch, "min")
            if lane == 0:
                last[0] = Int64(accepted)
                count[0] = Int64(accepted + 1)
                token[0] = Int64(verified[accepted])
                pos[0] += accepted + 1

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts={"Verified": cute.make_layout(T)})
        self.run_roles(SimpleNamespace(tensors=args))

    @cute.jit
    def __call__(self, partials, ids, state, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((partials, ids, state)).launch(
            **self.launch_config(grid=(1, 1, 1)), stream=stream
        )


@jit_cache
def compile_winners(op: WinnerKernel, gpu_arch: str):
    tensor = make_fake_compact_tensor
    scalar = tensor(Int64, (1,), assumed_align=8)
    return compile_tvm_ffi(
        op,
        tensor(Int32, (T, cute.sym_int(), 4)),
        tensor(Int64, (T,), assumed_align=8),
        (
            tensor(Int64, (T - 1,), assumed_align=8),
            scalar,
            tensor(Int32, (1,), assumed_align=4),
            scalar,
            scalar,
        ),
        gpu_arch=gpu_arch,
    )


class DenseKeys(WarpSpecialized):
    """Map the BF16 projection to the same softcapped partials as the NVFP4 head.

    The lookup preserves all four BF16 rounding points without materializing the
    full FP32 softcapped logits or running a separate vocabulary argmax.
    """

    def __init__(self):
        pass

    def get_name(self) -> str:
        return "glimmer_dense_keys"

    @role(warps=range(4))
    @cute.jit
    def reduce(self, p, *, me: Local):
        raw, keys, partials = p.tensors
        cta, row, _ = cute.arch.block_idx()
        start = cta * TILES // B200_SMS * M
        end = cutlass.min((cta + 1) * TILES // B200_SMS * M, Int32(VOCAB))
        bits = cute.recast_tensor(raw[row, None], Uint16)
        best = Int32(-2147483648)
        for i in cutlass.range_constexpr((TILES + B200_SMS - 1) // B200_SMS):
            offset = i * M + me.tid
            if start + offset < end:
                best = cutlass.max(best, keys[Int32(bits[start + offset])] - offset)
        winner = cute.arch.warp_redux_sync(best, "max")
        if me.lane == 0:
            partials[row, cta, me.warp] = winner

    @cute.kernel
    def kernel(self, args):
        self.begin_roles()
        self.run_roles(SimpleNamespace(tensors=args))

    @cute.jit
    def __call__(self, raw, keys, partials, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((raw, keys, partials)).launch(
            **self.launch_config(grid=(B200_SMS, T, 1)), stream=stream
        )


@jit_cache
def compile_dense_keys(op: DenseKeys, gpu_arch: str):
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (T, VOCAB)),
        make_fake_compact_tensor(Int32, (65536,)),
        make_fake_compact_tensor(Int32, (T, B200_SMS, 4)),
        gpu_arch=gpu_arch,
    )


class VocabHead:
    """Project to full logits, split argmax keys, or the draft's per-CTA top 16."""

    def __init__(
        self, head: NVFP4, config: ref.MuseGlimmerTextConfig | None = None, *, slots: int = 1
    ):
        if not 1 <= slots <= 4 or (config is None and slots != 1):
            raise ValueError("VocabHead takes 1..4 target slots or one draft slot")
        device = self.device = head.weight.device
        hw = hardware(device)
        self.arch = hw.gpu_arch
        self.ctas = hw.sms
        # As for the draft, TMA zero-fills the fourth block for three slots.
        self.tokens = slots * T
        self.rows = (4 if slots == 3 else slots) * T
        self.ops = tuple(
            HeadKernel.get_or_build(self.ctas, greedy, rows=self.rows, **STRICT_CHECKS)
            for greedy in (False, True)
        )
        self.topk_ops = ()
        if config is None and hw.b200_class:
            self.topk_ops = tuple(
                HeadKernel.get_or_build(
                    min(waves * self.ctas, MAX_LISTS), False, topk=True, rows=rows, **STRICT_CHECKS
                )
                for rows, waves in ((T, 1), (2 * T, 1), (4 * T, 2))
            )
        self.weights = (
            head.weight.view(torch.bfloat16),
            head.weight_scale.view(torch.uint8),
            head.weight_scale_2.view(1),
        )
        self.keys = greedy_keys(config, device)

    def kernels(self) -> list[tuple]:
        return [(compile_head, op, self.arch) for op in (*self.ops, *self.topk_ops)]

    def topk_kernel(self, rows: int) -> tuple:
        """The one compilation a (possibly padded) draft pass will use."""
        if not self.topk_ops:
            raise ValueError("topk requires a draft head on a B200-class device")
        op = next(op for op in self.topk_ops if rows <= op.capacity)
        return compile_head, op, self.arch

    def topk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft (IDs, scores) in [..., E, strips, 16], best first, for B <= 4."""
        if (
            x.ndim not in (2, 3)
            or x.shape[-1] != H
            or not 1 <= x.shape[-2] < T
            or (x.ndim == 3 and not 1 <= len(x) <= 4)
        ):
            raise ValueError(f"expected [E,{H}] or [B,E,{H}] with E in 1..15 and B in 1..4")
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert x.device == self.device and x.data_ptr() % 16 == 0
        flat = x.view(-1, H)
        compile_fn, op, arch = self.topk_kernel(len(flat))
        shape = (len(flat), op.ctas, TOP_K)
        out = x.new_empty(shape, dtype=torch.int32), x.new_empty(shape)
        compile_fn(op, arch)(flat, *self.weights, self.keys, out)
        shape = (*x.shape[:-1], op.ctas, TOP_K)
        return out[0].view(shape), out[1].view(shape)

    def project(self, x: torch.Tensor, *, greedy: bool) -> torch.Tensor:
        """Return per-warp argmax keys or dense BF16 logits, including any padded rows."""
        lengths = (T, T - 1) if self.tokens == T else (self.tokens,)
        assert x.ndim == 2 and len(x) in lengths and x.shape[1] == H
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert x.device == self.device and x.data_ptr() % 16 == 0
        out = (
            x.new_empty((self.rows, self.ctas, 4), dtype=torch.int32)
            if greedy
            else x.new_empty((self.rows, VOCAB))
        )
        compile_head(self.ops[greedy], self.arch)(x, *self.weights, self.keys, out)
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(x, greedy=False)[: len(x)]


class GreedyHead:
    """Project one or more target blocks and advance each speculative stream on device."""

    def __init__(self, weights: ref.Weights, vocab: VocabHead | None):
        self.head = weights.lm_head
        self.vocab = vocab
        device = weights.embed.device
        self.arch = hardware(device).gpu_arch
        self.winners = WinnerKernel.get_or_build(**STRICT_CHECKS)
        self.offsets = torch.arange(1, T + 1, device=device)
        if vocab is None:
            self.dense = DenseKeys.get_or_build(**STRICT_CHECKS)
            self.keys = greedy_keys(weights.config, device)

    def kernels(self) -> list[tuple]:
        calls = [(compile_winners, self.winners, self.arch)]
        if self.vocab is None:
            calls.append((compile_dense_keys, self.dense, self.arch))
        return calls

    def __call__(
        self,
        x: torch.Tensor,
        drafts: torch.Tensor,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        if self.vocab is not None:
            partials = self.vocab.project(x, greedy=True)
        else:
            raw = ref.linear(x, self.head)
            partials = raw.new_empty((T, B200_SMS, 4), dtype=torch.int32)
            compile_dense_keys(self.dense, self.arch)(raw, self.keys, partials)
        # Share the vocabulary pass but keep each block's prefix and bonus independent.
        # Only the real slots get a launch, even when the projection padded to four.
        slots = token.numel()
        last = token.new_empty(slots)
        drafts = drafts.view(slots, T - 1)
        out = out.view(slots, T + 1)
        launch = compile_winners(self.winners, self.arch)
        for i in range(slots):
            slot = slice(i, i + 1)
            state = drafts[i], token[slot], pos[slot], out[i, :1], last[slot]
            launch(partials[i * T : (i + 1) * T], out[i, 1:], state)
        return last
