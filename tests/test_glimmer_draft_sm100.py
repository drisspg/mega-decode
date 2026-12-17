"""DFlash replay against Transformers and the portable BF16 kernel, and its split-KV attention."""

import copy
import math
from types import SimpleNamespace

import cutlass
import pytest
import torch
import torch.nn.functional as F
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute
from transformers import (
    DynamicCache,
    MuseGlimmerAssistantConfig,
    MuseGlimmerAssistantModel,
    MuseGlimmerTextConfig,
)

from mega_decode.glimmer import draft_sm100, layer, layer_attention, ref
from mega_decode.glimmer.draft_sm100 import DraftKernel
from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS, HEAD_DIM

from .test_glimmer_layer import capture_layer_graph
from .test_glimmer_layer_attention import oracle as attention_oracle
from .test_glimmer_ref import assert_bf16_accuracy

TOKENS, NQ, NKV = draft_sm100.TOKENS, draft_sm100.NQ, draft_sm100.NKV


def oracle(model: MuseGlimmerAssistantModel, x: torch.Tensor, cache: ref.Cache, start: int):
    """Run HF on the same BF16 noise and committed prefix, before the final norm."""
    first = max(0, start - model.config.sliding_window)

    def prefix(t: torch.Tensor) -> torch.Tensor:
        return t[first:start].transpose(0, 1)[None].to(model.dtype)

    past = DynamicCache([(prefix(k), prefix(v)) for k, v in zip(cache.k, cache.v, strict=True)])
    positions = torch.arange(start, start + len(x), device=x.device)
    keys = torch.arange(first, start + len(x), device=x.device)
    # All noise rows see one another, but the left window moves with each query.
    mask = positions[:, None] - keys > model.config.sliding_window
    bias = torch.zeros_like(mask, dtype=model.dtype).masked_fill_(mask, -torch.inf)
    noise = x[None].to(model.dtype)
    out = model(
        noise_embeds=noise,
        context_hidden_states=noise[:, :0],
        position_ids=positions[None],
        attention_mask={"sliding_attention": bias},
        cache=past,
    )
    k = torch.stack([state.keys[0, :, -len(x) :] for state in past.layers])
    v = torch.stack([state.values[0, :, -len(x) :] for state in past.layers])
    return out.last_hidden_state[0], k.transpose(1, 2), v.transpose(1, 2)


def attention_bounds(q, keys, values, start: int, window: int):
    """BF16 SDPA, FP64 attention and FP64 P @ abs(V) of the last layer's prepared block."""
    first, end = max(0, start - window), start + len(q)
    age = torch.arange(start, end, device=q.device)[:, None] - torch.arange(
        first, end, device=q.device
    )
    mask = age.abs() <= window
    query = q.view(len(q), -1, HEAD_DIM).transpose(0, 1)
    key, value = (t[first:end].transpose(0, 1) for t in (keys, values))
    low = F.scaled_dot_product_attention(query, key, value, mask, enable_gqa=True)
    high = F.scaled_dot_product_attention(
        query.double(), key.double(), torch.cat((value, value.abs()), -1).double(),
        mask, enable_gqa=True,
    )  # fmt: skip
    result, magnitude = high.transpose(0, 1).chunk(2, -1)
    return (t.reshape_as(q) for t in (low.transpose(0, 1), result, magnitude))


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@torch.no_grad()
def test_draft_replay_after_rejection():
    # Two layers exercise both the next-layer QKV hints and the last-layer guard.
    config = MuseGlimmerAssistantConfig(num_hidden_layers=2, target_layer_ids=[0])
    tokens, window = config.block_size, config.sliding_window
    with torch.device("cuda"):
        model = MuseGlimmerAssistantModel._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()
    for weight in model.layers.parameters():
        if weight.ndim == 1:
            weight.uniform_(0.7, 1.3)

    model.norm = torch.nn.Identity()
    precise = copy.deepcopy(model).double()
    cache = ref.Cache.empty(config, window + 17 + tokens, device="cuda")
    stack = layer.Layers(config, model.layers, cache, tokens)
    assert isinstance(stack.op, DraftKernel) and stack.ctas == 144
    # Saving the residual as a tap requires the generic kernel on the same weights.
    control = layer.Layers(config, model.layers, cache, tokens, taps=(1,))
    assert isinstance(control.op, layer.LayerKernel)

    x = torch.randn(tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    graph, _ = capture_layer_graph(stack, x, pos)

    kv = (cache.k, cache.v)
    for tensor in kv:
        tensor.fill_(torch.nan)
    # The first rewind leaves a finite rejected suffix. Fill the cache exactly,
    # then rewind to a partial 16-key block with a poisoned future. Blocks of
    # SPLIT_MIN_KEYS keys or more split them across CTAs.
    split_start = draft_sm100.SPLIT_MIN_KEYS - tokens
    for start in (0, 128, 117, split_start - 1, split_start, window + 17, window - 1):
        pos.fill_(start)
        slots = slice(start, start + tokens)
        first = max(0, start - window)
        for tensor in kv:
            tensor[:, :first].fill_(torch.nan)
            tensor[:, first:start].uniform_(-1, 1)
            if start == window - 1:
                tensor[:, start + tokens :].fill_(torch.nan)
        expected_kv = [tensor.clone() for tensor in kv]
        x.normal_()
        eager = oracle(model, x, cache, start)
        high = oracle(precise, x, cache, start)
        expected_x = x.clone()
        taps = control(expected_x, pos)
        assert torch.equal(taps[:, 0], expected_x)
        for expected, tensor in zip(expected_kv, kv, strict=True):
            expected[:, slots] = tensor[:, slots]
            tensor[:, slots].fill_(torch.nan)
        for tensor in stack.scratch:
            tensor.fill_(torch.nan)
        # Include partially active writer cohorts at both counter boundaries.
        if start == 128:
            stack.state.fill_(-8)
        elif start == 117:
            stack.state.fill_(2**31 - 8)
        graph.replay()
        actual = x, cache.k[:, slots], cache.v[:, slots]
        for result, low, exact in zip(actual, eager, high, strict=True):
            assert_bf16_accuracy(result, low, exact)
        # Compare intermediates too: BF16 residual rounding can hide attention errors.
        # The last scratch holds split partials, unused by shorter blocks.
        intermediates = x, *stack.scratch[:6]
        assert all(torch.isfinite(t).all() for t in intermediates)
        split = start + tokens - first >= draft_sm100.SPLIT_MIN_KEYS
        if split:
            # Split attention sums in another order: bound the last layer's by FP64.
            q, attn = stack.scratch[1], stack.scratch[4]
            low, high, magnitude = attention_bounds(q, cache.k[-1], cache.v[-1], start, window)
            eps = torch.finfo(attn.dtype).eps
            budget = (low - high).abs() + eps * (magnitude + 2 * high.abs())
            assert ((attn - high).abs() <= budget).all()
        else:
            # The ordinary path materializes the projection before the residual add.
            norm, _, *rest = control.scratch
            for actual, expected in zip(intermediates, (expected_x, norm, *rest), strict=True):
                torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16))
        for expected, tensor in zip(expected_kv, kv, strict=True):
            assert torch.isfinite(tensor[:, slots]).all()
            if split:  # Only the first layer's new rows precede split attention.
                expected[1:, slots] = tensor[1:, slots]
            # Include the committed prefix and rejected suffix (even NaN payloads).
            torch.testing.assert_close(tensor.view(torch.int16), expected.view(torch.int16))


class SplitProbe(WarpSpecialized):
    """Test only: three launches stand in for the draft layer's PREPARED and SPLIT edges."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def get_name(self) -> str:
        return "glimmer_draft_split_probe"

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        q, k, v, keys, values, pos, freq, norms, out, partials = p.args
        t = cute.arch.block_idx()[0]
        start = Int32(pos[0])
        splits = draft_sm100.split_count(start, p.window)
        if cutlass.const_expr(p.phase == 0):
            layer_attention.prepare(
                me, q, k, v, keys, values, pos, freq, norms[0], norms[1],
                NQ, NKV, TOKENS, 1e-5, 1.0, p.rope,
            )  # fmt: skip
        elif cutlass.const_expr(p.phase == 1):
            kv, split = t % NKV, t // NKV
            if split < splits:
                first, end = draft_sm100.split_keys(start, p.window, split, splits)
                draft_sm100.attend_split(
                    me, q, keys, values, start, p.window, kv, first, end, self.buffer("DB"),
                    partials[None, None, None, split, kv], self.sync.sync,
                )  # fmt: skip
        elif me.warp < draft_sm100.GROUP:
            token, kv = t // NKV, t % NKV
            head = kv * draft_sm100.GROUP + me.warp
            draft_sm100.merge_split(
                me.lane, partials[None, me.warp, token, None, kv], splits,
                cute.local_tile(out[token, None], (HEAD_DIM,), (head,)),
            )  # fmt: skip

    @cute.kernel
    def kernel(self, args, rope, window, phase: cutlass.Constexpr):
        self.begin_roles(layouts={"DB": cute.make_layout(draft_sm100.DB_SHAPE)})
        self.run_roles(SimpleNamespace(args=args, rope=rope, window=window, phase=phase))

    @cute.jit
    def __call__(self, args: tuple, rope: Int32, window: Int32, stream: cuda.CUstream):
        grids = (48, draft_sm100.CTAS, TOKENS * NKV)
        for phase in cutlass.range_constexpr(3):
            self.kernel.set_name_prefix(f"{self.get_name()}_{phase}")
            self.kernel(args, rope, window, phase).launch(
                **self.launch_config(grid=(grids[phase], 1, 1)), stream=stream
            )


@jit_cache(persistent=False)
def compile_split_probe(op: SplitProbe, gpu_arch: str):
    capacity = cute.sym_int()
    q = make_fake_compact_tensor(BFloat16, (TOKENS, NQ * 128))
    k = make_fake_compact_tensor(BFloat16, (TOKENS, NKV * 128))
    cache = make_fake_compact_tensor(BFloat16, (capacity, NKV * 128))
    pos = make_fake_compact_tensor(Int64, (1,))
    freq = make_fake_compact_tensor(Float32, (64,))
    norm = make_fake_compact_tensor(BFloat16, (128,))
    shape = (draft_sm100.PARTIAL_ROW, draft_sm100.GROUP, TOKENS, draft_sm100.SPLITS, NKV)
    partials = make_fake_compact_tensor(Float32, shape, stride_order=(0, 1, 2, 3, 4))
    args = (q, k, k, cache, cache, pos, freq, (norm, norm), q, partials)
    return compile_tvm_ffi(op, args, Int32(1), Int32(1), gpu_arch=gpu_arch)


def split_edges(start: int, window: int) -> set[int]:
    """Keys on either side of each boundary between ``draft_sm100.split_keys`` ranges."""
    tile = draft_sm100.SPLIT_TILE
    lo, hi = max(0, start - window), start + TOKENS
    tiles = math.ceil((hi - lo) / tile)
    splits = min(draft_sm100.SPLITS, tiles)
    per = math.ceil(tiles / splits) * tile
    edges = set()
    for split in range(splits):
        first = min(lo + split * per, hi)
        end = min(first + per, hi)
        if first < end:
            edges |= {first - 1, first, end - 1, end}
    return edges


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions")
def test_split_attention_replay(requires_sm100_or_sm121):
    """Split-KV states merged across CTAs match the FP64 oracle within BF16 rounding."""
    op = SplitProbe.get_or_build()
    arch = requires_sm100_or_sm121.gpu_arch
    gen = torch.Generator(device="cuda").manual_seed(613)
    freq = ref.inverse_frequency(MuseGlimmerTextConfig(), "cuda")

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    for capacity, window in [
        (97, 13),  # One tile per split; later tokens see fewer early and new keys.
        (2083, 2048),  # The checkpoint window, dropping early keys, and an empty last split.
        (4133, 8192),  # A partial last tile.
    ]:
        q, k, v = rand(TOKENS, NQ * 128), rand(TOKENS, NKV * 128), rand(TOKENS, NKV * 128)
        keys, values = rand(capacity, NKV * 128), rand(capacity, NKV * 128)
        pos = torch.zeros(1, dtype=torch.long, device="cuda")
        norms = (rand(128), rand(128))
        out = torch.empty_like(q)
        shape = (NKV, draft_sm100.SPLITS, TOKENS, draft_sm100.GROUP, draft_sm100.PARTIAL_ROW)
        partials = torch.full(shape, torch.nan, device="cuda").permute(4, 3, 2, 1, 0)
        args = (q, k, v, keys, values, pos, freq, norms, out, partials)
        for start in (0, capacity - TOKENS, 24):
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
            edges = [r for r in split_edges(start, window) if 0 <= r < start]
            values[edges] *= 100
            query, expected_k, expected_v, low, high, magnitude = attention_oracle(
                args[:9], start, True, window, True
            )
            # Poison rows outside every query's window.
            first = max(0, start - window)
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
