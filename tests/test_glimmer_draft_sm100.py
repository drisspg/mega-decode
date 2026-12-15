"""DFlash replay against both Transformers and the portable BF16 kernel."""

import copy

import pytest
import torch
from transformers import DynamicCache, MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel

from mega_decode.glimmer import layer, ref
from mega_decode.glimmer.draft_sm100 import DraftKernel

from .test_glimmer_layer import capture_layer_graph
from .test_glimmer_ref import assert_bf16_accuracy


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


@pytest.mark.usefixtures("seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory")
@torch.no_grad()
def test_draft_replay_after_rejection():
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 148:
        pytest.skip("requires a 148-SM B200")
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
    cache = ref.Cache.empty(config, window + 17 + tokens)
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
    # then rewind to a partial 16-key block with a poisoned future. Both long
    # prefixes require recycling the score buffer without resetting softmax.
    for start in (0, 128, 117, window + 17, window - 1):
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
        # The ordinary path materializes the projection before the residual add.
        norm, _, *rest = control.scratch
        for actual, expected in zip((x, *stack.scratch), (expected_x, norm, *rest), strict=True):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16))
        for expected, tensor in zip(expected_kv, kv, strict=True):
            assert torch.isfinite(tensor[:, slots]).all()
            # Include the committed prefix and rejected suffix (even NaN payloads).
            torch.testing.assert_close(tensor.view(torch.int16), expected.view(torch.int16))
