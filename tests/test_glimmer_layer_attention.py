"""Exercise the persistent layer's attention phases without its projections or grid sync."""

import math
from types import SimpleNamespace

import cutlass
import pytest
import torch
import torch.nn.functional as F
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, cute
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import layer_attention, ref
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from mega_decode.megakernel.device import hardware


class Probe(WarpSpecialized):
    """Test only: stream ordering takes the place of the parent layer's grid barrier."""

    def __init__(self, nq: int, nkv: int, draft: bool, split: bool, paired: bool = False):
        self.split, self.paired = split, paired
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.nq, self.nkv, self.draft = nq, nkv, draft

    def get_name(self) -> str:
        return f"glimmer_attention_probe_{self.nq}_{self.nkv}_{int(self.draft)}"

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        q, k, v, keys, values, pos, freq, extra, out = p.args
        if cutlass.const_expr(self.draft):
            q_norm, k_norm = extra
            gate, scale = None, 1.0
        else:
            q_norm, k_norm = None, None
            gate, scale = extra[0], 3.87
        if cutlass.const_expr(p.prepare):
            layer_attention.prepare(
                me, q, k, v, keys, values, pos, freq, q_norm, k_norm,
                self.nq, self.nkv, q.shape[0], 1e-5, scale, p.rope,
            )  # fmt: skip
        else:
            if cutlass.const_expr(self.paired):
                # One task, one owner and one helper, even for a single visible key.
                pair = layer_attention.KVPair(
                    Int32(0), Boolean(True), cute.arch.block_idx()[0] == 1,
                    extra[1].iterator, extra[2],
                )  # fmt: skip
            else:
                pair = None
            layer_attention.attend(
                me, q, keys, values, pos, gate, out, self.nq, self.nkv,
                q.shape[0], p.window, self.draft,
                self.buffer("DB") if cutlass.const_expr(self.split) else None,
                self.sync.sync if cutlass.const_expr(self.split) else None,
                pair=pair,
            )  # fmt: skip

    @cute.kernel
    def kernel(self, args, rope, window, prepare: cutlass.Constexpr):
        self.begin_roles(layouts={"DB": cute.make_layout(layer_attention.SPLIT_FLOATS)})
        self.run_roles(SimpleNamespace(args=args, rope=rope, window=window, prepare=prepare))

    @cute.jit
    def __call__(self, args: tuple, rope: Int32, window: Int32, stream: cuda.CUstream):
        for phase in cutlass.range_constexpr(2):
            self.kernel.set_name_prefix(f"{self.get_name()}_{phase}")
            self.kernel(args, rope, window, phase == 0).launch(
                **self.launch_config(grid=(2 if self.paired else 48, 1, 1)),
                cooperative=self.paired,
                stream=stream,
            )


# The test package's source fingerprint excludes the kernel's mega_decode imports.
@jit_cache(persistent=False)
def compile_probe(op: Probe, gpu_arch: str):
    tokens, capacity = cute.sym_int(), cute.sym_int()
    q = make_fake_compact_tensor(BFloat16, (tokens, op.nq * 128))
    k = make_fake_compact_tensor(BFloat16, (tokens, op.nkv * 128))
    cache = make_fake_compact_tensor(BFloat16, (capacity, op.nkv * 128))
    pos = make_fake_compact_tensor(Int64, (1,))
    freq = make_fake_compact_tensor(Float32, (64,))
    norm = make_fake_compact_tensor(BFloat16, (128,))
    extra = (norm, norm) if op.draft else (q,)
    if op.paired:
        flag = make_fake_compact_tensor(Int32, (1,))
        partial = make_fake_compact_tensor(
            Float32, (4, COMPUTE_THREADS, 2, 1), stride_order=(0, 1, 2, 3)
        )
        extra = (q, flag, partial)
    args = (q, k, k, cache, cache, pos, freq, extra, q)
    return compile_tvm_ffi(op, args, Int32(1), Int32(1), gpu_arch=gpu_arch)


@pytest.mark.usefixtures("requires_sm100")
def test_empty_helper():
    """Every helper warp is empty. Only the owner has a key to normalize against."""
    op = Probe.get_or_build(8, 1, draft=False, split=True, paired=True)
    q = torch.ones((1, 8 * 128), device="cuda", dtype=torch.bfloat16)
    k = -torch.ones_like(q[:, :128])
    v = torch.arange(1, 129, device="cuda", dtype=q.dtype).view(1, 128)
    keys = k.new_full((16, 128), torch.nan)
    values = keys.clone()
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    freq = torch.zeros(64, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    partial = torch.full((1, 2, COMPUTE_THREADS, 4), torch.nan, device="cuda").permute(3, 2, 1, 0)
    out = torch.full_like(q, torch.nan)
    extra = (torch.zeros_like(q), flag, partial)
    args = (q, k, v, keys, values, pos, freq, extra, out)
    compile_probe(op, hardware(q.device).gpu_arch)(args, 0, 1)
    assert flag.item() == 0
    assert torch.equal(out.view(8, 128), (v / 2).expand(8, 128))  # sigmoid(0) = 1/2
    assert (partial[:, :, 0, 0] == 0).all()  # numerator
    assert (partial[1, :, 1, 0] == 0).all()  # denominator


def oracle(args, start: int, rope: bool, window: int, draft: bool):
    q, k, v, keys, values, _, freq, extra, out = args
    tokens = q.shape[0]
    end = start + tokens
    positions = torch.arange(start, end, device=q.device)
    q = ref.rms_norm(q.view(tokens, -1, 128), 1e-5)
    k = ref.rms_norm(k.view(tokens, -1, 128), 1e-5)
    if draft:
        q, k = q * extra[0], k * extra[1]
    else:
        q = q * 3.87
    if rope:
        angle = (positions[:, None, None] * freq).repeat(1, 1, 2)
        cs = angle.cos().bfloat16(), angle.sin().bfloat16()
        q, k = ref.rotate(q, *cs), ref.rotate(k, *cs)
    keys, values = keys.clone(), values.clone()
    keys[start:end], values[start:end] = k.flatten(1), v
    age = positions[:, None] - torch.arange(end, device=q.device)
    mask = age.abs() <= window if draft else (age >= 0) & (age < window)
    query = q.transpose(0, 1)
    key = keys[:end].view(end, -1, 128).transpose(0, 1)
    value = values[:end].view(end, -1, 128).transpose(0, 1)
    low = F.scaled_dot_product_attention(query, key, value, mask, enable_gqa=True)
    high = F.scaled_dot_product_attention(
        query.double(), key.double(), torch.cat((value, value.abs()), -1).double(),
        mask, enable_gqa=True,
    )  # fmt: skip
    low = low.transpose(0, 1).reshape_as(out)
    result, magnitude = high.transpose(0, 1).chunk(2, -1)
    result, magnitude = result.reshape_as(out), magnitude.reshape_as(out)
    if not draft:
        low = low * extra[0].sigmoid()
        gate = extra[0].double().sigmoid()
        result, magnitude = result * gate, magnitude * gate
    return q.flatten(1), keys, values, low, result, magnitude


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions")
@pytest.mark.parametrize(
    "nq,nkv,draft,split",
    [
        (32, 2, False, False),
        (20, 2, False, False),
        (32, 8, True, False),
        (4, 2, True, False),
        (32, 2, False, True),
        (20, 2, False, True),
        (24, 12, False, True),  # 192 tasks at width 16: four merges per CTA.
    ],
)
def test_attention_replay(nq, nkv, draft, split, requires_sm100_or_sm121):
    op = Probe.get_or_build(nq, nkv, draft, split)
    arch = requires_sm100_or_sm121.gpu_arch
    gen = torch.Generator(device="cuda").manual_seed(607)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    for tokens, capacity, window, rope in [
        (1, 2048, 2048, draft),
        (3, 65, 1, True),
        (9, 97, 19, False),  # A sliding window spanning a full tile and a partial tile.
        (16, 97, 13, True),
        (16, 2051, 2048, True),  # 64 tasks: some CTAs reuse the same split buffer.
    ]:
        q, k, v = rand(tokens, nq * 128), rand(tokens, nkv * 128), rand(tokens, nkv * 128)
        keys, values = rand(capacity, nkv * 128), rand(capacity, nkv * 128)
        pos = torch.zeros(1, dtype=torch.long, device="cuda")
        extra = (rand(128), rand(128)) if draft else (rand(*q.shape),)
        if not draft and window == 1:
            extra[0].fill_(-1)  # sigmoid(-1) is not representable in BF16.
        out = torch.empty_like(q)
        args = (q, k, v, keys, values, pos, freq, extra, out)
        compile_probe(op, arch)(args, int(rope), window)
        if tokens == 1:
            misses = compile_probe.cache_info().misses
        assert compile_probe.cache_info().misses == misses
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compile_probe(op, arch)(args, int(rope), window)
        for start in (0, capacity - tokens, 24):
            pos.fill_(start)
            # Dyadic samples keep the 128-term sum of squares exact for either FP32
            # reduction tree. Test every subsequent BF16 rounding boundary bitwise.
            for x in (q, k):
                x.random_(-128, 128, generator=gen).mul_(1 / 64)
            k[0, :128].mul_(2**-9)  # Exercise the RMS epsilon.
            v.normal_(generator=gen)
            original = q.clone()
            if start != 24:  # The rewind leaves rejected rows intact.
                for x in (keys, values):
                    x.normal_(generator=gen)[start:] = torch.nan
            query, expected_k, expected_v, low, high, magnitude = oracle(
                args, start, rope, window, draft
            )
            graph.replay()
            torch.testing.assert_close(q, query, atol=0, rtol=0)
            torch.testing.assert_close(keys, expected_k, equal_nan=True, atol=0, rtol=0)
            torch.testing.assert_close(values, expected_v, equal_nan=True, atol=0, rtol=0)
            if not draft and window == 1:
                # One visible V: only the sigmoid and product can round.
                assert not torch.equal(low, high.bfloat16())
                torch.testing.assert_close(out, low, atol=0, rtol=0)
            # P @ abs(V) bounds BF16 probability rounding even under cancellation.
            # Also allow BF16 rounding of PV, sigmoid and the gated product.
            eps = torch.finfo(q.dtype).eps
            budget = (low - high).abs() + eps * (magnitude + 2 * high.abs())
            excess = (out - high).abs() - budget
            assert excess.max() <= 0, (tokens, start, excess.max())

        # After the rewind, poison rows outside every query's window, then the
        # last new V, which only some queries can see (even for a local draft).
        saved = out.clone()
        q.copy_(original)
        first = max(0, start - window + int(not draft))
        values[:first] = values[start + tokens :] = torch.nan
        graph.replay()
        assert torch.equal(out, saved)
        kept = tokens - 1 - (window if draft else 0)
        if kept > 0:
            q.copy_(original)
            v[-1].fill_(torch.nan)
            graph.replay()
            assert torch.equal(out[:kept], saved[:kept])


class SplitProbe(WarpSpecialized):
    """Test only: three launches stand in for the target layer's Q_READY and SPLIT_DONE."""

    tokens, nq, nkv = 16, 32, 2
    parts = tokens // layer_attention.UNIT_TOKENS
    units = nkv * parts

    def __init__(self, limit: int):
        self.limit = limit
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self) -> str:
        return f"glimmer_split_attention_probe_{self.limit}"

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        q, k, v, keys, values, pos, freq, gate, out, partials = p.args
        t = cute.arch.block_idx()[0]
        start = Int32(pos[0])
        parts = self.parts
        splits = layer_attention.split_count(start, p.window, parts, self.limit)
        if cutlass.const_expr(p.phase == 0):
            layer_attention.prepare(
                me, q, k, v, keys, values, pos, freq, None, None,
                self.nq, self.nkv, self.tokens, 1e-5, 3.87, p.rope,
            )  # fmt: skip
        elif cutlass.const_expr(p.phase == 1):
            unit, split = t % self.units, t // self.units
            if split < splits:
                kv, part = unit // parts, unit % parts
                first, end = layer_attention.split_keys(start, part, p.window, split, splits)
                layer_attention.attend_split(
                    me, q, keys, values, start, p.window, kv, part, first, end,
                    self.buffer("DB"), partials[None, None, None, split, unit], self.sync.sync,
                )  # fmt: skip
        else:
            token, head = t // 4, (t % 4) * 8 + me.warp
            unit = head // layer_attention.GROUP * parts + token // layer_attention.UNIT_TOKENS
            layer_attention.merge_splits(
                me.lane, partials[None, None, None, None, unit], splits, token, head,
                gate[token, None], out[token, None], None,
            )  # fmt: skip

    @cute.kernel
    def kernel(self, args, rope, window, phase: cutlass.Constexpr):
        self.begin_roles(layouts={"DB": cute.make_layout(layer_attention.KV_STAGE_FLOATS)})
        self.run_roles(SimpleNamespace(args=args, rope=rope, window=window, phase=phase))

    @cute.jit
    def __call__(self, args: tuple, rope: Int32, window: Int32, stream: cuda.CUstream):
        grids = (48, self.units * self.limit, self.tokens * self.nq // 8)
        for phase in cutlass.range_constexpr(3):
            self.kernel.set_name_prefix(f"{self.get_name()}_{phase}")
            self.kernel(args, rope, window, phase).launch(
                **self.launch_config(grid=(grids[phase], 1, 1)), stream=stream
            )


@jit_cache(persistent=False)
def compile_split_probe(op: SplitProbe, gpu_arch: str):
    capacity = cute.sym_int()
    q = make_fake_compact_tensor(BFloat16, (op.tokens, op.nq * 128))
    k = make_fake_compact_tensor(BFloat16, (op.tokens, op.nkv * 128))
    cache = make_fake_compact_tensor(BFloat16, (capacity, op.nkv * 128))
    pos = make_fake_compact_tensor(Int64, (1,))
    freq = make_fake_compact_tensor(Float32, (64,))
    shape = (layer_attention.PARTIAL_ROW, layer_attention.GROUP, layer_attention.UNIT_TOKENS)
    partials = make_fake_compact_tensor(
        Float32, (*shape, op.limit, op.units), stride_order=(0, 1, 2, 3, 4)
    )
    args = (q, k, k, cache, cache, pos, freq, q, q, partials)
    return compile_tvm_ffi(op, args, Int32(1), Int32(1), gpu_arch=gpu_arch)


def split_edges(start: int, window: int, parts: int, limit: int) -> set[int]:
    """Keys on either side of each boundary between ``layer_attention.split_keys`` ranges."""
    tile = layer_attention.SPLIT_TILE

    def unit_keys(part):
        first_token = start + layer_attention.UNIT_TOKENS * part
        return max(0, first_token + 1 - window), first_token + layer_attention.UNIT_TOKENS

    lo, hi = unit_keys(parts - 1)
    splits = min(limit, math.ceil((hi - lo) / tile))
    edges = set()
    for part in range(parts):
        lo, hi = unit_keys(part)
        per = math.ceil(math.ceil((hi - lo) / tile) / splits) * tile
        for split in range(splits):
            first = min(lo + split * per, hi)
            end = min(first + per, hi)
            if first < end:
                edges |= {first - 1, first, end - 1, end}
    return edges


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions")
@pytest.mark.parametrize("limit", [32, 3])  # A single split per tile; many tiles per split.
def test_split_attention_replay(limit, requires_sm100_or_sm121):
    """Split-KV states merged across CTAs match the FP64 oracle within BF16 rounding."""
    op = SplitProbe.get_or_build(limit)
    arch = requires_sm100_or_sm121.gpu_arch
    gen = torch.Generator(device="cuda").manual_seed(611)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")
    tokens, nq, nkv = op.tokens, op.nq, op.nkv

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    for capacity, window in [
        (97, 13),  # One split per unit; tokens of one unit see different keys.
        (2051, 2048),  # A sliding window that drops early keys at a later start.
        (4133, 8192),  # Full attention: a partial last tile and trailing empty splits.
    ]:
        q, k, v = rand(tokens, nq * 128), rand(tokens, nkv * 128), rand(tokens, nkv * 128)
        keys, values = rand(capacity, nkv * 128), rand(capacity, nkv * 128)
        pos = torch.zeros(1, dtype=torch.long, device="cuda")
        gate, out = rand(*q.shape), torch.empty_like(q)
        shape = (op.units, limit, layer_attention.UNIT_TOKENS, layer_attention.GROUP)
        partials = torch.full(
            (*shape, layer_attention.PARTIAL_ROW), torch.nan, device="cuda"
        ).permute(4, 3, 2, 1, 0)
        args = (q, k, v, keys, values, pos, freq, gate, out, partials)
        for start in (0, capacity - tokens, 24):
            pos.fill_(start)
            for x in (q, k):
                x.random_(-128, 128, generator=gen).mul_(1 / 64)
            v.normal_(generator=gen)
            for x in (keys, values):
                if start == 24:  # The rewind leaves rejected rows intact.
                    x[:start].normal_(generator=gen)
                else:
                    x.normal_(generator=gen)[start:] = torch.nan
            # Spiked values on cached keys at split boundaries: a key dropped or counted
            # twice there moves the output far past the rounding budget.
            edges = [r for r in split_edges(start, window, op.parts, limit) if 0 <= r < start]
            values[edges] *= 100
            query, expected_k, expected_v, low, high, magnitude = oracle(
                args[:7] + ((gate,), out), start, True, window, False
            )
            # Poison rows outside every query's window.
            first = max(0, start - window + 1)
            for x in (keys, values, expected_k, expected_v):
                x[:first] = torch.nan
            compile_split_probe(op, arch)(args, 1, window)
            torch.testing.assert_close(q, query, atol=0, rtol=0)
            torch.testing.assert_close(keys, expected_k, equal_nan=True, atol=0, rtol=0)
            torch.testing.assert_close(values, expected_v, equal_nan=True, atol=0, rtol=0)
            eps = torch.finfo(q.dtype).eps
            budget = (low - high).abs() + eps * (magnitude + 2 * high.abs())
            excess = (out - high).abs() - budget
            assert excess.max() <= 0, (capacity, start, excess.max())
