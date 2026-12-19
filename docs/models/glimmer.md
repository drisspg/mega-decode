[← Back to README](../../README.md) · [Usage guide](../usage.md) · [Inside a Glimmer layer](../glimmer-internals.md)

# Muse Glimmer 1.5 30B

`--model glimmer` defaults to BF16. `--precision nvfp4` selects [Meta's NVFP4 checkpoint](#meta-nvfp4-checkpoint). Speculative decoding downloads the matching DFlash-2 assistant. The links below pin the exact Hub revisions; sizes are approximate downloads, not GPU memory requirements.

| Precision | Target | DFlash-2 assistant |
| --- | --- | --- |
| `bf16` | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) (59.6 GB) | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) (5.5 GB) |
| `nvfp4` | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) (17.4 GB) | [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43) (1.9 GB) |

The loader skips either target's vision tensors. With `--checkpoint DIR`, omit `--precision`: `DIR/config.json` determines the target format, and a local `DIR/assistant/` takes precedence over the matching Hub assistant. Use `--backend megakernel` to run without an assistant.

## Common Invocations

```bash
uv run --locked mega-decode --model glimmer pi
uv run --locked mega-decode --model glimmer serve
uv run --locked mega-decode --model glimmer --precision nvfp4 serve --max-len 262144
```

- **Reasoning effort:** `--reasoning-effort` accepts `low`, `medium`, `high` (default), or `xhigh`. Glimmer has no reasoning-off mode.
- **Context:** The cache defaults to 131,072 tokens. Set `--max-len` after the command for up to 1,048,576 tokens, subject to available GPU memory.
- **Verification width:** The default is `16`; use `--verify-tokens` to pick `2` to `16`. A smaller width reduces target work, though [DFlash-2](../../src/mega_decode/glimmer/dflash.py) still processes all 16 positions. Both assistants use grouped dynamic convolutions and a low-rank candidate selector that scores each candidate in the context of its predecessor. They share the target's token embeddings and vocabulary head.

## BF16 Decode vs. Prefill

Glimmer processes prompts in chunks with FlashAttention. During decode, each [target](../../src/mega_decode/glimmer/target_sm100.py) layer runs in a single GPU launch, overlapping weight reads with computation.

- On a **B200-class GPU (SM100 or SM103 with 148+ SMs) with 16-token verification**, the loader [packs target weights](../../src/mega_decode/glimmer/packing.py) in the order the decoder reads them so the decode kernel loads tiles directly. Prefill uses PyTorch dense linear layers, so each prompt chunk needs an extra read and write to unpack each matrix; unpacking one at a time avoids keeping another 50 GB of weights on the GPU.
- **Other widths and GPUs** use the [row-major kernel](../../src/mega_decode/glimmer/layer.py). Both paths use BF16 weights, but differing reduction orders can change logits and replies.

The SM103 dispatch is untested on real GB300 hardware. The fixed target first requests 148 CTAs and can retry with 136 if the driver refuses the cooperative launch. GPUs with fewer than 148 SMs start on the portable path, which still uses six stages and split KV on SM100 and SM103 targets.

To inspect the row-major and packed layer schedules with Warpdrive IKET traces, see [Inside a Glimmer layer](../glimmer-internals.md).

## Meta NVFP4 Checkpoint

The target uses ModelOpt `MIXED_PRECISION` with a BF16 KV cache:

- Attention projections, `embed_tokens` and `lm_head` use `W4A16_NVFP4` (4-bit weights with BF16 activations). The NVFP4 DFlash-2 assistant also uses `W4A16_NVFP4`.
- MLP gate, up and down projections use `NVFP4` (W4A4). Both weights and activations are quantized, using the checkpoint's static `input_scale` for activations.

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 pi
uv run --locked mega-decode --model glimmer --precision nvfp4 --temperature 0 chat
```

With 16-token verification on a B200-class GPU, the [SM100 NVFP4 head](../../src/mega_decode/glimmer/head_sm100.py) fuses greedy target selection into the projection instead of writing full logits. Other widths and GPUs, including GB10 and smaller SM100 parts, use the [portable layer](../../src/mega_decode/glimmer/layer.py) on the same packed weights. Portable and B200 reductions can round differently.

The [SM100 target schedule](../../src/mega_decode/glimmer/target_sm100.py) keeps attention, normalization and the MLP in one launch per layer:

- [Two groups of warps](../../src/mega_decode/glimmer/target_sm100_quant.py) expand NVFP4 weights directly into tensor memory for BF16 tensor cores.
- MLP gate and up share one matrix multiply. Warp 8 reuses the direct-weight ring to stream activations for the down projection.
- In full-attention layers, a separate variant splits the block's keys over 136 CTAs once the block starts at 4,096 or more keys: 8 units (a K/V head and 4 tokens) times 17 splits of 32-key tiles. Each split keeps its own FP32 online softmax, and one warp per token and head merges the splits' log2 states. This changes the reduction order, so long greedy continuations can diverge. The host picks the split stack per run, from its first fed position. Chat captures a graph for each stack.

**Custom recipe constraints:** Gate and up must use matching formats. Within each shared input group (Q/K/V/attention gate or MLP gate/up), if any projection uses W4A4 or FP8, all must use that format with the same input scale. Otherwise the fused runner raises `layer_quant.UnsupportedRecipe`; use `ref.ReferenceTarget` for unfused verification. Quantized KV caches are not supported.

### NVFP4 rounding contract

The NVFP4 KV cache of the full-attention layers (`--kv-cache nvfp4`) and the W4A4 activations quantize each 16-value block with two IEEE FP32 divisions, each rounded once to nearest even:

```
scale = E4M3(div.rn(max |x|, 6))    saturating at 448
code  = E2M1(div.rn(x, scale))      saturating at ±6
```

For the KV cache `x` is the BF16 key (after its norm) or value. For an activation it is the BF16 input times the FP32 reciprocal of the projection's `input_scale`. The host oracles ([`megakernel/kv_cache.py`](../../src/mega_decode/megakernel/kv_cache.py), [`modelopt.quantize_nvfp4_activations`](../../src/mega_decode/glimmer/modelopt.py)) and the device kernels agree bit for bit.

This is the project's own contract, not a copy of one ModelOpt build, whose kernels differ from each other: 0.39.0 divides with Triton's `/` (`div.full`), later code multiplies by `rcp_rn(scale)`, and TensorRT-LLM uses an approximate reciprocal. Against ModelOpt's kernels the codes differ only where the quotient is an exact rounding tie, and then by one adjacent E2M1 code: 42 of 882 KV tie cases, and 2,457 to 2,668 of 79,380 adversarial MLP-activation tie cases across the checkpoint's 90 distinct input scales. For example, with scale 0.46875 the value 2.34375 is exactly 5 scales and rounds to the even code 4.0 here, to 6.0 there.

## B200 Step Benchmark

The December 2026 B200 result of **about 83% of the nominal 8 TB/s** was for the previous BF16 release, not Glimmer 1.5. It measured a batch-1 greedy step with a 63-token prefix and 16-token verification. The [benchmark](../../src/mega_decode/glimmer/bench.py) counts matrix bytes — including repeated uses of the vocabulary head and assistant K/V weights — divided by the time for one full step (draft, verify, accept, and cache updates). This is not a DRAM counter, a per-token rate, or a performance guarantee.
