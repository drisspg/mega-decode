"""The grouped Torch prefill and its handoff to speculative decode."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.inkling import chat, prefill, quant, ref, spec
from mega_decode.megakernel.formats import MXFP8, NVFP4

from .test_inkling_quant import fp64_experts_out, random_layer
from .test_megakernel_spec import ScriptedDrafter, ScriptedTarget, target_next


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
@torch.no_grad()
@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_prefill_experts(fmt):
    """The packed grouped GEMMs against the fp64 oracle, including an overloaded expert
    and empty experts. Applying the NVFP4 row scale after rounding the dot to bf16
    would also change which 4-bit codes are selected for the down projection.
    """
    dense, tensors = random_layer(fmt)
    w13, w2 = (quant.QuantExperts.from_checkpoint(*t) for t in tensors)
    packed = replace(dense, w13=w13, w2=w2)
    config = ref.InklingConfig(hidden_size=256, num_experts=16, experts_per_token=4)
    gen = torch.Generator(device="cuda").manual_seed(1)
    for n in (32, 137):
        x = (torch.randn(n, 256, device="cuda", generator=gen) * 3).bfloat16()
        choices = torch.rand(n, 13, device="cuda", generator=gen)
        choices[:, 3] = 2
        experts = choices.topk(4, sorted=False).indices
        weights = torch.rand(n, 4, device="cuda", generator=gen) * 2
        args = x, experts, weights
        expected = fp64_experts_out(config, dense, *args)
        with torch.compiler.set_stance("default" if n == 32 else "fail_on_recompile"):
            actual = prefill.grouped_experts(config, packed, *args)
        assert actual.dtype == torch.bfloat16 and actual.isfinite().all()
        # As for the dense oracle, the final fp32 sum is rounded once to bf16. Allow
        # one extra bf16 rounding for a different dot-product reduction order.
        reference = ref.experts_out(config, dense, *args).double()
        for order in (2, float("inf")):
            error = (actual.double() - expected).norm(p=order, dim=1)
            baseline = (reference - expected).norm(p=order, dim=1)
            allowance = 0.5 * torch.finfo(torch.bfloat16).eps * expected.norm(p=order, dim=1)
            assert torch.all(error <= baseline + allowance), (error - baseline).amax()


@pytest.mark.usefixtures("requires_cuda")
@pytest.mark.parametrize("prompt", [3, 4, 8, 9])
def test_verify_prefill_commits_real_rows_and_returns_the_last_logits(prompt):
    start, width = 30, 4

    target = ScriptedTarget(width)

    def decode_block(tokens, pos, cache, *, features=False, project=True):
        logits, taps = target(tokens, pos)
        return (logits, taps) if project else taps

    decoder = SimpleNamespace(block_tokens=width, decode_block=decode_block)
    cache = SimpleNamespace(k=torch.empty(0, device="cuda"))
    backend = chat.MegakernelSpec.__new__(chat.MegakernelSpec)
    backend.target = spec.DecoderTargetBlock(decoder, cache)
    backend.drafter = ScriptedDrafter(width, [0], max_len=64)
    ids = list(range(7, 7 + prompt))
    logits = backend.prefill(ids, start)
    last = start + prompt - 1
    assert logits.argmax().item() == target_next(torch.tensor(ids[-1]), torch.tensor(last)).item()
    expected = torch.zeros_like(backend.drafter.committed)
    expected[start : last + 1] = 1
    assert torch.equal(backend.drafter.committed, expected)
    assert backend.drafter.last.item() == last


def test_chunk_short_convolution():
    """Mask stale history, then read and overwrite the ring across a wrap."""
    kernel = ref.InklingConfig().conv_kernel
    ring = torch.full((ref.CONV_RING, 8), float("nan"), dtype=torch.bfloat16)
    reference = ring.clone()
    gen = torch.Generator().manual_seed(7)
    weight = torch.randn(8, kernel, generator=gen)
    start = 0
    for count in (1, ref.CONV_RING, 3, ref.CONV_RING + 1):
        positions = torch.arange(start, start + count)
        x = torch.randn(count, 8, generator=gen, dtype=torch.bfloat16)
        kernels = prefill.chunk_kernels(start, positions, kernel)
        actual = kernels.short_conv(ring, x, weight, positions, kernel)
        expected = ref.short_conv(reference, x, weight, positions, kernel)
        assert actual.isfinite().all() and torch.equal(
            actual.view(torch.int16), expected.view(torch.int16)
        )
        assert torch.equal(ring.view(torch.int16), reference.view(torch.int16))
        start += count


@pytest.mark.parametrize(
    "k, new, remaining",
    [(4, 511, 511), (4, 512, 4), (4, 513, 1), (4, 4123, 3), (2, 515, 1), (8, 519, 7)],
)
def test_incremental_prefill_keeps_the_retry_block(monkeypatch, k, new, remaining):
    """An unaligned cached prefix, a full or partial final block, and several chunks.
    Record absolute positions and token IDs at each tap in lieu of running the 48 visits.
    """
    start = 37
    ids = list(range(100, 100 + new))
    visits = (1, 3, 4)
    cache = torch.full((start + new,), -1)
    draft = torch.full((len(cache), len(visits)), -1)

    def forward(weights, tokens, positions, target, offset, kernels, observe):
        assert 0 < len(tokens) <= 2048
        assert positions[0] == offset
        assert (target[positions] == -1).all()
        target[positions] = tokens
        for visit in range(5):
            observe(visit, tokens + visit)

    def commit(features, offset):
        draft[offset : offset + len(features)] = features

    def blocks(tail, offset):
        # Server.rewind will reconstruct the very last block using this same path.
        assert tail == ids[-remaining:] and offset == start + new - remaining
        return torch.tensor(tail[-1])

    monkeypatch.setattr(ref, "hidden_states", forward)
    backend = SimpleNamespace(
        weights=SimpleNamespace(embed=torch.empty(0), config=ref.InklingConfig()),
        cache=cache,
        drafter=SimpleNamespace(config=SimpleNamespace(target_visits=visits), commit_rows=commit),
        tokens_per_step=k,
        prefill_blocks=blocks,
    )
    spans = []
    assert (
        prefill.prefill_prompt(backend, ids, start, reserve=lambda a, b: spans.append((a, b)))
        == ids[-1]
    )
    assert spans[-1] == (start + new - remaining, start + new)
    if new == 4123:
        assert spans[:-1] == [(37, 1411), (1411, 2785), (2785, 4157)]
    end = start + new - remaining
    expected = torch.full_like(cache, -1)
    expected[start:end] = torch.tensor(ids[: end - start])
    assert torch.equal(cache, expected)
    expected_features = expected[:, None].expand_as(draft).clone()
    expected_features[start:end] += torch.tensor(visits)
    assert torch.equal(draft, expected_features)


@torch.no_grad()
@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_warm_prefill_flex_attend_avoids_recompiles():
    """Warming zero-prefix and cached-prefix chunks of ``WARM_CHUNK`` tokens prevents
    FlexAttention recompiles on real prompt chunk sizes."""
    from mega_decode.inkling.prefill_attention import flex_attend

    torch._dynamo.reset()
    device = torch.device("cuda")
    h, kv, d, extent = 24, 8, 128, 1024
    cache_k = torch.randn(kv, 4096, d, device=device, dtype=torch.bfloat16)
    cache_v = torch.randn(kv, 4096, d, device=device, dtype=torch.bfloat16)

    def call(start: int, q_len: int, full: bool) -> torch.Tensor:
        first = 0 if full else max(0, start - extent + 1)
        span = slice(first, start + q_len)
        q = torch.randn(q_len, h, d, device=device, dtype=torch.bfloat16).transpose(0, 1)
        rel = torch.randn(q_len, h, extent, device=device, dtype=torch.bfloat16).transpose(0, 1)
        sinks = torch.randn(q_len, h, device=device, dtype=torch.bfloat16).transpose(0, 1)[
            ..., None
        ]
        return flex_attend(q, cache_k[:, span], cache_v[:, span], rel, sinks, full, None)

    warm = prefill.WARM_CHUNK
    for full in (False, True):
        call(0, warm, full)
        call(warm, warm, full)
    with torch.compiler.set_stance("fail_on_recompile"):
        for start, q_len in ((0, 508), (1500, 508), (0, 1388), (1388, 1388)):
            for full in (False, True):
                out = call(start, q_len, full)
                assert out.shape == (h, q_len, d) and out.isfinite().all()
