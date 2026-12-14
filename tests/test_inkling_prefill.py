"""The grouped Torch prefill and its handoff to speculative decode."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.inkling import chat, prefill, quant, ref
from mega_decode.megakernel.formats import MXFP8, NVFP4

from .inkling_tiny import requires_sm100_or_sm121  # noqa: F401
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

    class Target(ScriptedTarget):
        def features(self, tokens, pos):
            return self(tokens, pos)[1]

    backend = chat.MegakernelSpec.__new__(chat.MegakernelSpec)
    backend.tokens_per_step = width
    backend.target = Target(width)
    backend.drafter = ScriptedDrafter(width, [0], max_len=64)
    backend.weights = SimpleNamespace(embed=torch.empty(0, device="cuda"))
    ids = list(range(7, 7 + prompt))
    logits = backend.prefill(ids, start)
    last = start + prompt - 1
    assert logits.argmax().item() == target_next(torch.tensor(ids[-1]), torch.tensor(last)).item()
    expected = torch.zeros_like(backend.drafter.committed)
    expected[start : last + 1] = 1
    assert torch.equal(backend.drafter.committed, expected)
    assert backend.drafter.last.item() == last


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
        weights=SimpleNamespace(embed=torch.empty(0)),
        cache=cache,
        drafter=SimpleNamespace(config=SimpleNamespace(target_visits=visits), commit_rows=commit),
        tokens_per_step=k,
        prefill_blocks=blocks,
    )
    assert prefill.prefill_prompt(backend, ids, start) == ids[-1]
    end = start + new - remaining
    expected = torch.full_like(cache, -1)
    expected[start:end] = torch.tensor(ids[: end - start])
    assert torch.equal(cache, expected)
    expected_features = expected[:, None].expand_as(draft).clone()
    expected_features[start:end] += torch.tensor(visits)
    assert torch.equal(draft, expected_features)
