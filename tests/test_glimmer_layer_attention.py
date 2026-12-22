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
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, cute
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import layer_attention, ref
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.formats import BF16, KV_BLOCK, NVFP4
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv, quantize_nvfp4_kv

from .test_glimmer_tree import paths_for


class Probe(WarpSpecialized):
    """Test only: stream ordering takes the place of the parent layer's grid barrier."""

    def __init__(self, nq: int, nkv: int, draft: bool, split: bool, paired: bool = False,
                 kv: str = BF16, batched: bool = False, phases: tuple[int, ...] = (0, 1)):  # fmt: skip
        self.split, self.paired = split, paired
        # Phase 0 prepares Q and appends K/V, phase 1 attends.
        self.kv, self.batched, self.phases = kv, batched, phases
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.nq, self.nkv, self.draft = nq, nkv, draft

    def get_name(self) -> str:
        variant = f"_{self.kv}_{int(self.batched)}_{''.join(map(str, self.phases))}"
        return f"glimmer_attention_probe_{self.nq}_{self.nkv}_{int(self.draft)}{variant}"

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
        for phase in self.phases:
            self.kernel.set_name_prefix(f"{self.get_name()}_{phase}")
            self.kernel(args, rope, window, phase == 0).launch(
                **self.launch_config(grid=(2 if self.paired else 48, 1, 1)),
                cooperative=self.paired,
                stream=stream,
            )


# The test package's source fingerprint excludes the kernel's mega_decode imports.
def fake_cache(kv: str, *rows, width: int):
    """A K or V cache argument: (rows, width) BF16 or NVFP4 code and scale byte planes."""
    if kv == BF16:
        return make_fake_compact_tensor(BFloat16, (*rows, width))
    return (
        make_fake_compact_tensor(Uint8, (*rows, width // 2)),
        make_fake_compact_tensor(Uint8, (*rows, width // KV_BLOCK), assumed_align=8),
    )


@jit_cache(persistent=False)
def compile_probe(op: Probe, gpu_arch: str):
    tokens, capacity = cute.sym_int(), cute.sym_int()
    q = make_fake_compact_tensor(BFloat16, (tokens, op.nq * 128))
    k = make_fake_compact_tensor(BFloat16, (tokens, op.nkv * 128))
    if op.batched:
        sequences = cute.sym_int()
        cache = fake_cache(op.kv, sequences, capacity, width=op.nkv * 128)
        pos = make_fake_compact_tensor(Int32, (sequences,), assumed_align=4)
    else:
        cache = fake_cache(op.kv, capacity, width=op.nkv * 128)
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
        (32, 8, True, True),
        (4, 2, True, True),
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

    def __init__(
        self, limit: int, kv: str = BF16, phases: tuple[int, ...] = (0, 1, 2), tree: bool = False
    ):
        self.limit, self.kv, self.phases, self.tree = limit, kv, phases, tree
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self) -> str:
        variant = f"_{self.kv}_{''.join(map(str, self.phases))}"
        tree = "_tree" if self.tree else ""
        return f"glimmer_split_attention_probe_{self.limit}{variant}{tree}"

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        q, k, v, keys, values, pos, freq, gate, out, partials = p.args
        t = cute.arch.block_idx()[0]
        start, _ = layer_attention._blocks(keys, pos, self.tokens)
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
                if cutlass.const_expr(self.tree):
                    paths = pos[1]
                    first, end = layer_attention.tree_split_keys(start, p.window, split, splits)
                else:
                    paths = None
                    first, end = layer_attention.split_keys(start, part, p.window, split, splits)
                layer_attention.attend_split(
                    me, q, keys, values, start, p.window, kv, part, first, end,
                    self.buffer("DB"), partials[None, None, None, split, unit], self.sync.sync,
                    paths=paths,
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
        for phase in self.phases:
            self.kernel.set_name_prefix(f"{self.get_name()}_{phase}")
            self.kernel(args, rope, window, phase).launch(
                **self.launch_config(grid=(grids[phase], 1, 1)), stream=stream
            )


@jit_cache(persistent=False)
def compile_split_probe(op: SplitProbe, gpu_arch: str):
    capacity = cute.sym_int()
    q = make_fake_compact_tensor(BFloat16, (op.tokens, op.nq * 128))
    k = make_fake_compact_tensor(BFloat16, (op.tokens, op.nkv * 128))
    cache = fake_cache(op.kv, capacity, width=op.nkv * 128)
    pos = make_fake_compact_tensor(Int64, (1,))
    if op.tree:
        pos = pos, make_fake_compact_tensor(Int32, (op.tokens, op.tokens + 1), assumed_align=4)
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


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions")
@pytest.mark.parametrize("limit", [32, 3])
def test_tree_split_attention(limit, requires_sm100_or_sm121):
    """Every node attends to the prefix and its own ancestors, as the last row of a linear
    block would, wherever the block falls in the tiles and the splits."""
    op = SplitProbe.get_or_build(limit, tree=True)
    launch = compile_split_probe(op, requires_sm100_or_sm121.gpu_arch)
    gen = torch.Generator(device="cuda").manual_seed(617)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")
    tokens, nq, nkv = op.tokens, op.nq, op.nkv
    branches = [[0, 3, 4, 6, 8, 15], [0, 1, 2, 5, 7, 10, 12, 14], [0, 1, 2, 5, 9, 11, 13]]
    trees = ([list(range(tokens))], branches, [[0, node] for node in range(1, tokens)])

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    gate = rand(tokens, nq * 128)
    partials = split_partials(
        (op.units, limit, layer_attention.UNIT_TOKENS, layer_attention.GROUP)
    )

    def attend(inputs, block, window):
        q, k, v, keys, values = (x.clone() for x in inputs)
        out = torch.empty_like(q)
        partials.fill_(torch.nan)
        launch((q, k, v, keys, values, block, freq, gate, out, partials), 1, window)
        return keys, values, out

    # Blocks at a tile boundary, inside one tile and across two, before any prefix, and
    # with windows whose lower edge differs between depths.
    for start, window in (
        (0, 8192), (32, 8192), (37, 8192), (91, 8192), (24, 13), (90, 40), (2059, 2048),
    ):  # fmt: skip
        for tree in trees:
            q, k = (rand(tokens, n * 128) for n in (nq, nkv))
            for x in (q, k):
                x.random_(-128, 128, generator=gen).mul_(1 / 64)
            v = rand(tokens, nkv * 128)
            keys, values = (rand(start + tokens + 5, nkv * 128) for _ in range(2))
            keys[start:] = values[start:] = torch.nan
            pos = torch.tensor([start], device="cuda")
            block = pos, paths_for(*tree).to("cuda")
            inputs = (q, k, v, keys, values)
            stored_k, stored_v, actual = attend(inputs, block, window)
            for branch in tree:
                # Later rows of a shorter branch only pad the oracle's block.
                order = branch + [0] * (tokens - len(branch))
                linear = (q[order], k[order], v[order], keys, values, pos, freq)
                _, expected_k, expected_v, low, high, magnitude = oracle(
                    (*linear, (gate[order],), actual), start, True, window, False
                )
                eps = torch.finfo(q.dtype).eps
                budget = (low - high).abs() + eps * (magnitude + 2 * high.abs())
                excess = ((actual[order] - high).abs() - budget)[: len(branch)]
                assert excess.max() <= 0, (start, window, branch, excess.max())
                rows = [start + node for node in branch]
                for stored, expected in ((stored_k, expected_k), (stored_v, expected_v)):
                    assert torch.equal(stored[rows], expected[start : start + len(branch)])

                # No query may read a key it cannot see, even with zero probability: rows
                # before every window, and nodes off the branch.
                poison = [x.clone() for x in inputs]
                for x in poison[:3]:
                    x[[node for node in range(tokens) if node not in branch]] = torch.nan
                for x in poison[3:]:
                    x[: max(0, start - window + 1)] = torch.nan
                *_, poisoned = attend(poison, block, window)
                assert torch.equal(poisoned[branch], actual[branch])


NAN_SCALE = 0x7F  # An E4M3 NaN: a decoded row of NaNs.


def nvfp4_cache(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernels' NVFP4 code and scale byte planes of a BF16 (..., heads x 128) cache."""
    planes = quantize_nvfp4_kv(x.unflatten(-1, (-1, 128)))
    return planes.codes.flatten(-2), planes.scales.view(torch.uint8).flatten(-2)


def decoded(cache: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    codes, scales = cache
    planes = NVFP4Planes(
        codes.unflatten(-1, (-1, 64)), scales.view(torch.float8_e4m3fn).unflatten(-1, (-1, 8))
    )
    return dequantize_nvfp4_kv(planes).flatten(-2)


def nvfp4_history(rand, rows: tuple[int, ...], width: int, starts: list[int], steps: int):
    """NVFP4 planes of random history: some empty and some large blocks, some whose peak
    passes 6 x 448 (the scale saturates and codes clip), and NaN scales past each sequence's
    block, which attention must never read."""
    history = rand(*rows, width)
    history[..., ::7, :16] = 0
    history[..., 1::5, :] *= 300
    history[..., 2::9, :16] *= 4000
    codes, scales = nvfp4_cache(history)
    assert (scales == 0x7E).any()  # 448, the largest finite E4M3 scale
    for seq, start in enumerate(starts):
        scales.view(-1, *scales.shape[-2:])[seq, start + steps :] = NAN_SCALE
    return codes, scales


def appended(cache, bf16: torch.Tensor, starts: list[int], steps: int):
    """``cache`` with each sequence's block rows of ``bf16`` quantized in place of its own."""
    expected = tuple(t.clone() for t in cache)
    for seq, start in enumerate(starts):
        rows = slice(start, start + steps)
        new = nvfp4_cache(bf16.view(-1, *bf16.shape[-2:])[seq, rows])
        for dst, src in zip(expected, new, strict=True):
            dst.view(-1, *dst.shape[-2:])[seq, rows] = src
    return expected


def probe_extra(gate: torch.Tensor, paired: bool) -> tuple:
    """``Probe``'s gate, and a paired probe's fresh flag and partials."""
    if not paired:
        return (gate,)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    partial = torch.empty((1, 2, COMPUTE_THREADS, 4), device="cuda")
    return gate, flag, partial.permute(3, 2, 1, 0)


def split_partials(shape: tuple[int, ...]) -> torch.Tensor:
    full = torch.full((*shape, layer_attention.PARTIAL_ROW), torch.nan, device="cuda")
    return full.permute(4, 3, 2, 1, 0)


def assert_planes_equal(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)


@pytest.mark.parametrize(
    "nq,nkv,split,paired,batched",
    [
        (32, 2, False, False, False),  # One warp per task, in registers.
        (32, 2, True, False, False),  # Eight warps stripe one task.
        (20, 2, True, False, False),  # A partial tile of query heads.
        (8, 1, True, True, False),  # A KVPair owner and helper.
        (32, 2, False, False, True),  # Independent sequences.
        (32, 2, True, False, True),
    ],
)
def test_nvfp4_attention_equals_bf16_on_decoded_cache(
    nq, nkv, split, paired, batched, requires_sm100_or_sm121
):
    """NVFP4 appends store the BF16 kernel's own K/V rows quantized, and attention over NVFP4 rows
    equals BF16 attention over their exact values, bit for bit."""
    arch = requires_sm100_or_sm121.gpu_arch
    variant = {"paired": paired, "batched": batched}
    nvfp4 = Probe.get_or_build(nq, nkv, False, split, kv=NVFP4, **variant)
    prepare = Probe.get_or_build(nq, nkv, False, split, phases=(0,), **variant)
    attend = Probe.get_or_build(nq, nkv, False, split, phases=(1,), **variant)
    gen = torch.Generator(device="cuda").manual_seed(613)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")
    sequences = 3 if batched else 1

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    cases = [
        (1, 300, 300, False),
        (16, 97, 13, True),
        (5, 2100, 2048, True),
        (16, 300, 300, False),
    ]
    for steps, capacity, window, rope in cases[:1] if paired else cases:
        tokens = sequences * steps
        q, k, v = rand(tokens, nq * 128), rand(tokens, nkv * 128), rand(tokens, nkv * 128)
        for x in (q, k):
            x.random_(-128, 128, generator=gen).mul_(1 / 64)
        gate = rand(*q.shape)
        rows = (sequences, capacity) if batched else (capacity,)
        for starts in ([0], [capacity - steps], [capacity // 2 + 3]):
            if batched:
                starts = [starts[0], capacity - steps - starts[0] // 3, starts[0] // 2]
                pos = torch.tensor(starts, dtype=torch.int32, device="cuda")
            else:
                pos = torch.tensor(starts, dtype=torch.long, device="cuda")
            keys = nvfp4_history(rand, rows, nkv * 128, starts, steps)
            values = nvfp4_history(rand, rows, nkv * 128, starts, steps)
            history = tuple(t.clone() for t in keys), tuple(t.clone() for t in values)

            q_nvfp4, out = q.clone(), torch.empty_like(q)
            args = (q_nvfp4, k, v, keys, values, pos, freq, probe_extra(gate, paired), out)
            compile_probe(nvfp4, arch)(args, int(rope), window)

            q_bf16, bf16_keys, bf16_values = q.clone(), *map(decoded, history)
            expected = torch.empty_like(q)
            args = (
                q_bf16,
                k,
                v,
                bf16_keys,
                bf16_values,
                pos,
                freq,
                probe_extra(gate, paired),
                expected,
            )
            compile_probe(prepare, arch)(args, int(rope), window)
            assert torch.equal(q_nvfp4, q_bf16)
            assert_planes_equal(keys, appended(history[0], bf16_keys, starts, steps))
            assert_planes_equal(values, appended(history[1], bf16_values, starts, steps))

            args = (
                q_bf16,
                k,
                v,
                decoded(keys),
                decoded(values),
                pos,
                freq,
                probe_extra(gate, paired),
                expected,
            )
            compile_probe(attend, arch)(args, int(rope), window)
            assert not expected.isnan().any()
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
                steps,
                capacity,
                starts,
            )


@pytest.mark.parametrize("limit", [32, 3])
def test_nvfp4_split_attention_equals_bf16_on_decoded_cache(limit, requires_sm100_or_sm121):
    """The split-KV path from 4096 keys: register-staged NVFP4 tiles equal BF16 tiles of their
    exact values, bit for bit, and the appended rows quantize the BF16 kernel's own."""
    arch = requires_sm100_or_sm121.gpu_arch
    nvfp4 = SplitProbe.get_or_build(limit, kv=NVFP4)
    prepare = SplitProbe.get_or_build(limit, phases=(0,))
    attend = SplitProbe.get_or_build(limit, phases=(1, 2))
    gen = torch.Generator(device="cuda").manual_seed(617)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")
    tokens, nq, nkv = nvfp4.tokens, nvfp4.nq, nvfp4.nkv

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    cases = [
        (4133, 8192, 4117, True),
        (4200, 8192, 4100, True),
        (6000, 2048, 5000, True),
        (36, 8192, 17, False),  # A short history leaves most splits empty.
        (4112, 8192, 4096, False),  # The first block that splits, NoPE as full attention is.
    ]
    for capacity, window, start, rope in cases:
        q, k, v = rand(tokens, nq * 128), rand(tokens, nkv * 128), rand(tokens, nkv * 128)
        for x in (q, k):
            x.random_(-128, 128, generator=gen).mul_(1 / 64)
        gate = rand(*q.shape)
        pos = torch.tensor([start], dtype=torch.long, device="cuda")
        keys = nvfp4_history(rand, (capacity,), nkv * 128, [start], tokens)
        values = nvfp4_history(rand, (capacity,), nkv * 128, [start], tokens)
        history = tuple(t.clone() for t in keys), tuple(t.clone() for t in values)
        shape = (nvfp4.units, limit, layer_attention.UNIT_TOKENS, layer_attention.GROUP)

        q_nvfp4, out = q.clone(), torch.empty_like(q)
        args = (q_nvfp4, k, v, keys, values, pos, freq, gate, out, split_partials(shape))
        compile_split_probe(nvfp4, arch)(args, int(rope), window)

        q_bf16, bf16_keys, bf16_values = q.clone(), *map(decoded, history)
        expected = torch.empty_like(q)
        args = (
            q_bf16,
            k,
            v,
            bf16_keys,
            bf16_values,
            pos,
            freq,
            gate,
            expected,
            split_partials(shape),
        )
        compile_split_probe(prepare, arch)(args, int(rope), window)
        assert torch.equal(q_nvfp4, q_bf16)
        assert_planes_equal(keys, appended(history[0], bf16_keys, [start], tokens))
        assert_planes_equal(values, appended(history[1], bf16_values, [start], tokens))

        args = (
            q_bf16,
            k,
            v,
            decoded(keys),
            decoded(values),
            pos,
            freq,
            gate,
            expected,
            split_partials(shape),
        )
        compile_split_probe(attend, arch)(args, int(rope), window)
        assert not expected.isnan().any()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (capacity, start)
