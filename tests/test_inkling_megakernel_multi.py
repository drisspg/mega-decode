"""The multi-token Inkling 2 Mini visit launch (``mega_decode.inkling.multi_kernel``, a runner
with ``tokens`` > 1) on quantized experts against the oracle over a block of consecutive tokens:
its attention half against ``ref.attention_block`` (``start=None``; causal inside the block, the
block's new keys crossing a 64-key block and the sliding window, convolutions reaching back into
the block and the rings), its MLP half against ``ref.mlp_block`` on the launch's own residual
(each token's routing, the union of their experts), with message gates, and stale cache rows it
must ignore; and the multi-token message launch. Both expert engines are checked at 4 and 8
tokens; native block-scaled MMA is also checked at 2."""

from dataclasses import replace

import pytest
import torch

from mega_decode.inkling import quant, ref
from mega_decode.inkling.dynamic_moe import (
    InklingDynamicTcVisitKernel,
)
from mega_decode.inkling.fast import FAST
from mega_decode.inkling.megakernel import (
    InklingMsgMegakernel,
    InklingVisitMegakernel,
    MessageGates,
)
from mega_decode.inkling.multi_kernel import (
    InklingMultiQuantVisitKernel,
)
from mega_decode.inkling.multi_tc_kernel import (
    InklingMultiTcVisitKernel,
)
from mega_decode.megakernel.formats import NVFP4

from .test_inkling_megakernel_visit import (
    CACHE_ULPS,
    CONFIG,
    MAX_ULPS,
    MLP_ULPS,
    RING_ULPS,
    activation_format,
    check_activations,
    check_gates,
    check_visit,
    clone,
    oracle_messages,
    random_cache,
    random_core_layer,
    random_inputs,
    random_layer,
    random_pass,
    restore,
    scale_ulps,
    ulps,
    with_quantized_experts,
)

pytestmark = pytest.mark.usefixtures(
    "requires_sm100_or_sm121", "fp32_bf16_matmul_reductions", "release_cuda_memory"
)


# (tokens, layer, blocks, positions, checked): a sliding NVFP4 layer at the chat's default block of 4
# tokens from position 0 (convolutions and keys only inside the block), across a 64-key block
# edge and past the sliding window; a full MXFP8 block-boundary layer at 8 tokens (two 16-row MMA
# tiles of query rows, o_proj split in quarters) reading 4 blocks, also past
# ``log_scaling_floor`` (each token's own log scale). Positions 200, 448, 1001 and 1200 put
# the newest split at 4, 7, 16 and 10: partial and complete groups of four in the merge.
CASES = [
    (4, 1, 1, (0, 60, 200, 1001, 1100), True),
    (4, 23, 4, (130, 8990), True),
    (8, 23, 4, (130, 200, 448, 1001, 1200, 8990), False),
]


@pytest.mark.parametrize(
    "native,tokens,layer,blocks,positions,checked",
    [(native, *case) for native in (False, True) for case in CASES]
    + [
        (True, 2, 1, 1, (60, 62, 200), False),
        (True, 2, 23, 4, (60,), False),  # Six (query, token) prologue owners on a full layer.
        (True, 8, 1, 1, (60, 68), False),
    ],
)
@torch.no_grad()
def test_block_visit_random_weights(
    request, native, tokens, layer, blocks, positions, checked, gpu_hardware
):
    if native:
        request.getfixturevalue("requires_blackwell")
    if tokens == 8 and CONFIG.is_full(layer) and gpu_hardware.gb10:
        pytest.skip("8 tokens' input rows exceed GB10 shared memory on full layers")
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(
        w, activation_format(layer), 10, unsigned_nvfp4=native
    )
    runner = InklingVisitMegakernel(
        CONFIG,
        (quantized,),
        tokens=tokens,
        checked=checked,
        tcgen05=None if native else False,
    )
    engine = InklingMultiTcVisitKernel if native else InklingMultiQuantVisitKernel
    assert isinstance(runner.launch_of(quantized, layer, messages=False).op, engine)
    cache = random_cache(CONFIG, visits=2, max_len=9024, seed=layer)
    for case, pos in enumerate(positions):
        h, states = random_inputs(CONFIG, blocks, seed=100 * layer + case, tokens=tokens)
        check_visit(runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized)


@pytest.mark.parametrize(
    "layer,starts,steps",
    [
        (1, (0, 63, 64, 1100), 1),
        (23, (8199, 1), 1),
        (1, (63, 1100), 2),
        (23, (8199, 0), 2),
        (1, (63, 1100), 4),
        (23, (8199, 0, 63), 2),
        (1, (63, 0, 1100, 17), 2),
        (11, (8199, 0, 63, 17), 2),
    ],
    ids=["sliding", "full", "paired-sliding", "paired-full", "2x4", "3x2", "4x2", "gated-full"],
)
@torch.no_grad()
def test_independent_visit(layer, starts, steps):
    """One quantized visit against independent oracle histories, including a shared expert."""
    sequences = len(starts)
    tokens = sequences * steps
    config = CONFIG
    gated = config.loop_start <= layer < config.loop_end
    build = random_core_layer if gated else random_layer
    packed, w = with_quantized_experts(
        build(config, layer, seed=layer), activation_format(layer), 10, unsigned_nvfp4=True
    )
    packed.router_bias[0] = 2  # all tokens take expert 0, with the rest chosen independently
    runner = InklingVisitMegakernel(config, (packed,), tokens=tokens, sequences=sequences)
    gates = messages = None
    if gated:
        queries, block, partial = random_pass(config, 1, seed=layer + 100, tokens=tokens)
        gates = MessageGates((packed,), queries, tokens=tokens).layer(0, block, partial)
        messages = oracle_messages(queries, block, partial)[0]
    h, blocks = random_inputs(config, 2 if gated else 1, seed=layer, tokens=tokens)
    positions = torch.tensor(starts, device=h.device)
    capacity = ((max(starts) + steps - 1) // 64 + 1) * 64
    cache = ref.InklingCache.empty(
        replace(config, num_layers=2, num_passes=1), capacity, device=h.device, sequences=sequences
    )
    slots = cache.slots()
    expected = []
    for i, (slot, pos) in enumerate(zip(slots, starts, strict=True)):
        oracle = random_cache(config, 2, capacity, seed=layer + i)
        restore(slot, oracle)
        lo = 0 if config.is_full(layer) else max(0, pos + 1 - config.sliding_window)
        for tensor in (slot.k, slot.v):
            tensor[1, :, :lo] = float("nan")
            tensor[1, :, pos:] = float("nan")
        row = slice(i * steps, (i + 1) * steps)
        offsets = torch.arange(pos, pos + steps, device=h.device)
        resid, _ = ref.attention_block(
            config,
            w,
            layer,
            1,
            h[row],
            [b[row] for b in blocks],
            messages[row] if gated else None,
            oracle,
            offsets,
            None,
            FAST,
        )
        expected.append((row, offsets, oracle, resid, lo))

    out = runner(packed, layer, 1, h, blocks, cache, positions, gates=gates)
    residual = runner.residual()
    # As in check_visit, isolate activation quantization from attention rounding, then
    # use the actual activation rows to check down projection and the last convolution.
    mlp = ref.block_residual(w.mlp_query[None], blocks, residual)
    x = mlp[:, 0]
    if gated:
        launch = runner.launch_of(packed, layer, messages=True)
        attn = ref.block_residual(w.attn_query, blocks, h).expand(-1, 3, -1)
        streams = torch.cat((attn, mlp), dim=1)
        x = check_gates(config, launch, w, streams, messages, gates)[:, 3]
    x = ref.rms_norm(x, w.post_norm, config.rms_eps).bfloat16()
    experts, weights = ref.route(config, w, x)
    assert torch.equal(runner.routed_experts(packed), experts.sort(dim=-1).values)
    assert tokens < runner.union_size().item() == experts.unique().numel() < experts.numel()
    routed, acts = check_activations(runner, config, w, x, experts, weights)
    down = ref.declared_down(w, x, routed, acts)
    for i, (row, offsets, oracle, resid, lo) in enumerate(expected):
        assert ulps(residual[row] - h[row], resid - h[row]).max() <= MAX_ULPS
        conv = ref.short_conv(
            oracle.conv_mlp[1], down[row], w.mlp_conv, offsets, config.conv_kernel
        )
        assert scale_ulps(out[row], (residual[row] + conv).bfloat16()).max() <= MLP_ULPS
        slot, pos = slots[i], starts[i]
        for name in ("k", "v"):
            actual, wanted = getattr(slot, name), getattr(oracle, name)
            assert torch.equal(actual[0], wanted[0])
            assert actual[1, :, :lo].isnan().all()
            assert torch.equal(actual[1, :, lo:pos], wanted[1, :, lo:pos])
            limit = MESSAGE_CACHE_ULPS if gated else CACHE_ULPS
            assert ulps(actual[1, :, offsets], wanted[1, :, offsets]).max() <= limit
            assert actual[1, :, pos + steps :].isnan().all()
        for name, budget in (
            ("conv_k", RING_ULPS),
            ("conv_v", RING_ULPS),
            ("conv_attn", MAX_ULPS),
            ("conv_mlp", MLP_ULPS),
        ):
            actual, wanted = getattr(slot, name), getattr(oracle, name)
            rows = offsets % ref.CONV_RING
            assert ulps(actual[1, rows], wanted[1, rows]).max() <= budget, name
            assert torch.equal(actual[0], wanted[0]), name
            untouched = torch.ones(ref.CONV_RING, device=h.device, dtype=torch.bool)
            untouched[rows] = False
            assert torch.equal(actual[1, untouched], wanted[1, untouched]), name


# A gate's h rounding flip moves its whole gated stream by ~1e-3 relative, which reaches the k/v
# cache rows: 3 ulps measured on a block's rows.
MESSAGE_CACHE_ULPS = 4.0


@pytest.mark.parametrize(
    "tokens,engine",
    [
        pytest.param(4, InklingMultiQuantVisitKernel, id="warp-mma-t4"),
        pytest.param(4, InklingMultiTcVisitKernel, id="tcgen05-static-t4"),
        pytest.param(8, InklingDynamicTcVisitKernel, id="tcgen05-dynamic-t8"),
    ],
)
@torch.no_grad()
def test_block_message_visit_random_weights(request, tokens, engine):
    """Compare the standalone messages and the full NVFP4 visit's q, k, v and MLP gates
    with the oracle, including the dynamic visit's three-query prologue copy at T=8."""
    config, layer, pos = CONFIG, 11, 60
    native = engine is not InklingMultiQuantVisitKernel
    if native:
        request.getfixturevalue("requires_blackwell")
    w = random_core_layer(config, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, 20, unsigned_nvfp4=native)
    queries, block, partial = random_pass(config, 1, seed=layer, tokens=tokens)
    gates = MessageGates((quantized,), queries, tokens=tokens)
    InklingMsgMegakernel(config, gates)(block, partial)
    messages = oracle_messages(queries, block, partial)[0]  # (tokens, 4, hidden)
    torch.testing.assert_close(
        gates.messages.view(4, tokens, -1).transpose(0, 1), messages, atol=1e-5, rtol=1e-5
    )
    runner = InklingVisitMegakernel(
        config, (quantized,), tokens=tokens, tcgen05=None if native else False
    )
    assert type(runner.launch_of(quantized, layer, messages=True).op) is engine
    cache = random_cache(config, visits=2, max_len=1216, seed=layer)
    h, states = random_inputs(config, 2, seed=layer, tokens=tokens)
    check_visit(
        runner, dense, layer, 1, h, states, cache, pos, launch_w=quantized,
        messages=messages, gates=gates.layer(0, block, partial), cache_ulps=MESSAGE_CACHE_ULPS,
    )  # fmt: skip


@torch.no_grad()
def test_block_visit_ignores_stale_cache_rows():
    """Cache rows from the block's position on hold no keys yet, and in sliding layers rows
    before the first token's window are out of every token's (zero probabilities): NaNs there
    give the outputs, residual and stored rows of zeros there, bit for bit. At 1100 the window's
    first key falls inside a KV block."""
    tokens, layer, pos = 4, 1, 1100
    w, _ = with_quantized_experts(random_layer(CONFIG, layer, seed=layer), NVFP4, seed=10)
    runner = InklingVisitMegakernel(CONFIG, (w,), tokens=tokens)
    cache = random_cache(CONFIG, visits=1, max_len=1216, seed=layer)
    h, states = random_inputs(CONFIG, 1, seed=layer, tokens=tokens)
    lo = pos - (CONFIG.sliding_window - 1)
    results = []
    for fill in (0.0, float("nan")):
        mine = clone(cache)
        for rows in (slice(None, lo), slice(pos, None)):
            mine.k[:, :, rows] = fill
            mine.v[:, :, rows] = fill
        out = runner(w, layer, 0, h, states, mine, torch.tensor([pos], device="cuda")).clone()
        results.append((out, runner.residual().clone(), mine.k[:, :, lo : pos + tokens],
                        mine.v[:, :, lo : pos + tokens]))  # fmt: skip
    for zero, nan in zip(*results):
        assert torch.equal(zero, nan)


@torch.no_grad()
def test_block_visit_kv_commit_crossing_max_len():
    """Only the real prefix of a padded final block fits in the cache. An unguarded store
    would overwrite the start of the next head, or the next visit for the last head."""
    tokens, layer, pos = 4, 1, 126
    w, dense = with_quantized_experts(random_layer(CONFIG, layer, seed=layer), NVFP4, seed=10)
    runner = InklingVisitMegakernel(CONFIG, (w,), tokens=tokens, tcgen05=False)
    cache = random_cache(CONFIG, visits=2, max_len=128, seed=layer)
    expected = clone(cache)
    h, blocks = random_inputs(CONFIG, 1, seed=layer, tokens=tokens)
    valid = cache.max_len - pos
    positions = torch.arange(pos, cache.max_len, device=h.device)
    ref.attention_block(
        CONFIG, dense, layer, 0, h[:valid], [b[:valid] for b in blocks], None, expected,
        positions, None, FAST,
    )  # fmt: skip
    runner(w, layer, 0, h, blocks, cache, positions[:1])
    for name in ("k", "v"):
        actual, wanted = getattr(cache, name), getattr(expected, name)
        assert torch.equal(actual[1], wanted[1]), name
        assert torch.equal(actual[0, :, :pos], wanted[0, :, :pos]), name
        assert ulps(actual[0, :, pos:], wanted[0, :, pos:]).max() <= CACHE_ULPS, name


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_block_visit_mxfp8_extreme_weight_scale_falls_back():
    """A checkpoint-legal E8M0 scale can overflow before the reference dot."""
    layer = 23
    w, _ = with_quantized_experts(
        random_layer(CONFIG, layer, seed=layer), activation_format(layer), seed=10
    )
    for matrix, scale in ((w.w13, 109), (w.w2, 254)):
        byte = matrix.scale.view(-1)[:1]
        saved = byte.clone()
        byte.fill_(scale)
        runner = InklingVisitMegakernel(CONFIG, (w,), tokens=4)
        for messages in (False, True):
            assert isinstance(
                runner.launch_of(w, layer, messages).op, InklingMultiQuantVisitKernel
            )
        byte.copy_(saved)


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_block_visit_tcgen05_fallback():
    """Negative NVFP4 scales (``bit 7 == 1``) and ``tcgen05=False`` fall back cleanly to
    ``InklingMultiQuantVisitKernel`` while matching the oracle."""
    layer, tokens, pos = 1, 4, 60
    w = random_layer(CONFIG, layer, seed=layer)
    quantized, dense = with_quantized_experts(w, NVFP4, seed=10)
    quantized.w13.scale.view(-1)[0] |= 0x80
    dense = quant.dense_layer(quantized)
    runner_neg = InklingVisitMegakernel(CONFIG, (quantized,), tokens=tokens)
    assert isinstance(
        runner_neg.launch_of(quantized, layer, messages=False).op, InklingMultiQuantVisitKernel
    )
    cache = random_cache(CONFIG, visits=2, max_len=256, seed=layer)
    h, states = random_inputs(CONFIG, 1, seed=100, tokens=tokens)
    check_visit(runner_neg, dense, layer, 1, h, states, cache, pos, launch_w=quantized)

    q_pos, dense_pos = with_quantized_experts(w, NVFP4, seed=10, unsigned_nvfp4=True)
    runner_off = InklingVisitMegakernel(CONFIG, (q_pos,), tokens=tokens, tcgen05=False)
    assert isinstance(
        runner_off.launch_of(q_pos, layer, messages=False).op, InklingMultiQuantVisitKernel
    )
    check_visit(runner_off, dense_pos, layer, 1, h, states, cache, pos, launch_w=q_pos)
