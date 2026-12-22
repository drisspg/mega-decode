"""Qwen4 DFlash2 consumes the next attention input for each tapped layer."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.qwen4 import block, dflash, prefill, ref

from .test_qwen4_spec import CONFIG


def test_block_copies_mixed_scratch_before_reuse(monkeypatch):
    # Stand in for the GPU halves with a shared, overwritten mixer buffer.
    c = replace(
        CONFIG, hidden_size=2048, hc_count=4, layer_types=(ref.LINEAR,) * 40, ple_layers=()
    )
    embed = torch.arange(3, dtype=torch.bfloat16)[:, None].expand(-1, c.hidden_size)
    layers = [
        SimpleNamespace(ple=None, attn_hc=i, mixer=None, mlp_hc=None, moe=None)
        for i in range(c.num_layers)
    ]
    weights = SimpleNamespace(config=c, layers=layers, embed=embed, fp8=False)
    cache = ref.Qwen4Cache.empty(c, 8, device="cpu")

    class Attention:
        def __init__(self, config, tokens, **kwargs):
            self.shell = SimpleNamespace(
                buffers={"mixed": embed.new_empty(tokens, config.hidden_size)}
            )

        def __call__(self, layer, mixer, conv, state, h, start, other, **kwargs):
            torch.add(h[:, : c.hidden_size], layer, out=self.shell.buffers["mixed"])

    monkeypatch.setattr(block.geometry, "check_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(block, "BlockGdnHalf", Attention)
    monkeypatch.setattr(block, "BlockMlpHalf", lambda *args, **kwargs: lambda *a, **kw: None)
    monkeypatch.setattr(block, "block_logits", lambda weights, h: h[:, :1].float())
    mtp = block.BlockTarget(weights, cache, 3)
    target = block.BlockTarget(weights, cache, 3, taps=(19, 23, 27, 31, 35))
    for ids in (torch.tensor([1, 0, 2]), torch.tensor([2, 1, 0])):
        logits, features = target(ids, torch.tensor([0]))
        baseline, streams = mtp(ids, torch.tensor([0]))
        torch.testing.assert_close(logits, baseline, rtol=0, atol=0)
        torch.testing.assert_close(streams, embed[ids].repeat(1, 4), rtol=0, atol=0)
        assert features.shape == (3, 10240) and features.is_contiguous()
        expected = torch.cat([embed[ids] + i for i in (20, 24, 28, 32, 36)], dim=1)
        torch.testing.assert_close(features, expected, rtol=0, atol=0)

    # Both passes reuse the same scratch; the first four rows must survive the second.
    wide = block.DoubleBlock(block.BlockTarget(weights, cache, 4, taps=(19, 35)))
    ids = torch.tensor([0, 1, 2, 0, 2, 1, 0, 1])
    logits, features = wide(ids, torch.tensor([0]))
    torch.testing.assert_close(cache.tokens, ids)
    torch.testing.assert_close(logits, embed[ids, :1].float())
    torch.testing.assert_close(features, torch.cat([embed[ids] + i for i in (20, 36)], dim=1))


def test_prefill_commits_taps_in_checkpoint_order_across_chunks(monkeypatch):
    c = replace(CONFIG, hc_count=4, layer_types=(ref.INDEXED,) * 6, ple_layers=())
    weights = ref.random_weights(c, device="cpu")
    inputs, actual, positions = [], [], []

    def attention(config, w, cache, slot, x, *args):
        inputs.append(x)
        return ref.indexed_attention(config, w, cache, slot, x, *args)

    def commit(features, rows):
        actual.append(features)
        positions.append(rows)

    def run(commit, **kwargs):
        cache = ref.Qwen4Cache.empty(c, 8, device="cpu")
        prefill.prefill_prompt(weights, cache, [1, 2], 0, commit, **kwargs)
        return prefill.prefill_prompt(
            weights, cache, [3, 4, 5, 6, 7], 2, commit, chunk_size=2, **kwargs
        )

    # Skip an entire chunk, keep the last row of the second and all of the final chunk.
    monkeypatch.setattr(dflash, "CAPACITY", 2)
    logits = run(None, kernels=replace(ref.REFERENCE, indexed_attention=attention))
    tapped = run(commit, taps=(3, 0, 1, 4), kernels=ref.REFERENCE)
    torch.testing.assert_close(tapped, logits, rtol=0, atol=0)
    kept = torch.tensor([0, 1, 5, 6])
    assert torch.equal(torch.cat(positions), kept)
    layers = [torch.cat(inputs[i :: c.num_layers]) for i in (4, 1, 2, 5)]
    torch.testing.assert_close(torch.cat(actual), torch.cat(layers, dim=1)[kept], rtol=0, atol=0)


@pytest.mark.parametrize("taps", [(1,), (0, 0)])
def test_invalid_tap_layers(taps):
    weights = ref.random_weights(CONFIG, device="cpu")
    with pytest.raises(ValueError, match="tap layers"):
        ref.HCTaps(weights, 1, taps)
