[← Back to README](../../README.md) · [Usage guide](../usage.md) · [Inside a Glimmer layer](../glimmer-internals.md)

# Muse Glimmer 30B

The default BF16 [target](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) is a 59.6 GB download, and `--precision nvfp4` selects [NVIDIA's 24.7 GB NVFP4/FP8 checkpoint](#nvidia-nvfp4--fp8-checkpoint) instead. The loader skips either checkpoint's vision tensors. Speculative decoding also loads the 5.1 GB [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/tree/c676cce91658f9568aaf264a416211e2782735b7). With `--checkpoint DIR`, a local `DIR/assistant/` takes precedence over the Hub assistant. Use `--backend megakernel` to run without it.

## Common Invocations

```bash
uv run --locked mega-decode --model glimmer pi
uv run --locked mega-decode --model glimmer serve
uv run --locked mega-decode --model glimmer --precision nvfp4 serve
```

- **Reasoning effort:** `--reasoning-effort` accepts `low`, `medium`, `high` (default), or `xhigh`. Glimmer has no reasoning-off mode.
- **Cache & verification width:** Maximum cache is 131,072 tokens. Default verification width is `16`; use `--verify-tokens` to pick `2` to `16`. A smaller width reduces target work, though [DFlash](../../src/mega_decode/glimmer/dflash.py) still processes all 16 positions.

## BF16 Decode vs. Prefill

Glimmer processes prompts in chunks with FlashAttention. During decode, each [target](../../src/mega_decode/glimmer/target_sm100.py) and [assistant](../../src/mega_decode/glimmer/draft_sm100.py) layer runs in a single GPU launch, overlapping weight reads with computation.

- On a **B200-class GPU (SM100 or SM103 with 148+ SMs) with 16-token verification**, the loader [packs target weights](../../src/mega_decode/glimmer/packing.py) in the order the decoder reads them so the decode kernel loads tiles directly. Prefill uses PyTorch dense linear layers, so each prompt chunk needs an extra read and write to unpack each matrix; unpacking one at a time avoids keeping another 50 GB of weights on the GPU.
- **Other widths and GPUs** use the [row-major kernel](../../src/mega_decode/glimmer/layer.py). Both paths use BF16 weights, but differing reduction orders can change logits and replies.

On SM103 (GB300), the packed target, mixed FP8/NVFP4 recipes, vocabulary head, DFlash and portable kernels compiled offline for `sm_103a` with CuTeDSL 4.8.1. This dispatch is untested on real GB300 hardware. The fixed target first requests 148 CTAs and can retry with 136 if the driver refuses the cooperative launch. GPUs with fewer than 148 SMs start on the portable path, which still uses six stages and split KV on SM100 and SM103 targets.

To inspect the row-major and packed layer schedules with Warpdrive IKET traces, see [Inside a Glimmer layer](../glimmer-internals.md).

## NVIDIA NVFP4 & FP8 Checkpoint

`--precision nvfp4` downloads the [NVIDIA mixed checkpoint](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4/tree/47818374517751c48c55cde2621594926b1888b6), and DFlash uses the same BF16 assistant. With `--checkpoint DIR`, the `quantization_config` in `DIR/config.json` selects the weights, as `ref.load_weights` does in Python. Glimmer accepts only ModelOpt `MIXED_PRECISION` recipes: FP8 weights with static input scales and W4A16 NVFP4 weights (group 16) with BF16 activations. Any other quantization fails at startup, including NVFP4 activations (W4A4) or a quantized KV cache. It never falls back to BF16 weights.

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 pi
uv run --locked mega-decode --model glimmer --precision nvfp4 --temperature 0 chat
```

The checkpoint runs on the same GPUs as BF16. B200-class GPUs (SM100 or SM103 with 148+ SMs) at 16-token verification run the fixed SM100 target and NVFP4 vocabulary head described below. Other widths and GPUs, including GB10 and smaller SM100 parts, run the portable layer on the same weights: it is slower and rounds differently. The GB10 build compiles in the offline PTX checks, but this checkpoint has not run on a GB10.

- The target and BF16 assistant share the packed vocabulary head; prefill uses separate projections and FlashAttention. With 16-token verification on a B200-class GPU, the [SM100 NVFP4 head](../../src/mega_decode/glimmer/head_sm100.py) fuses greedy selection into the projection instead of writing full logits. Greedy IDs match softcap-then-argmax of the head's own logits exactly. Its reduction rounds slightly differently from the Triton fallback: on random inputs on a GB200, 840 of 3.2 million logits differed, by at most 0.03125.
- During decode, the [portable layer](../../src/mega_decode/glimmer/layer.py) reads packed weights directly. For 16-token verification on a B200-class GPU, it uses this [SM100 target schedule](../../src/mega_decode/glimmer/target_sm100.py):
  - [Two groups of warps](../../src/mega_decode/glimmer/target_sm100_quant.py) expand NVFP4 weights directly into tensor memory for BF16 tensor cores.
  - When MLP gate and up are both NVFP4, they share one matrix multiply, and down can consume completed activation prefixes while remaining gate/up tiles finish.
  - For an NVFP4 (W4) down projection, warp 8 reuses the direct-weight ring to stream activations.
  - FP8 projections use the checkpoint's activation scales and native FP8 tensor cores.
  - As down finishes, idle warps prefetch tiles of the next layer's Q/K/V and attention gate weights into L2 when both layers use the same BF16 or FP8 format for those projections.
  - At `min(prefix, window) >= 1024`, two CTAs split each attention task, except in layers with W4 Q and in packed BF16 decode. The split changes the softmax and PV reduction order, so long greedy continuations can diverge. In two GB200 checks against FP64 attention, per-layer relative L2 error was comparable to the unsplit kernel's: no layer's error increased by more than 0.008 percentage points.
  - In a fully quantized target, full-attention layers, including those with W4 Q, use a separate variant that splits the block's keys over 136 CTAs once the block starts at 4,096 or more keys: 8 units (a K/V head and 4 tokens) times 17 splits of 32-key tiles. Each split keeps its own FP32 online softmax, and one warp per token and head merges the splits' log2 states, so this reduction order also differs from the unsplit kernel's. The host picks the split stack per run, from its first fed position: the chat captures a graph for each stack, so each sampling policy costs a second graph of about 22 MiB.
  - Attention, normalization, and the MLP stay in one launch: 52 target kernels for 52 layers.
- Portable and B200 reductions can round differently.
- **Custom recipe constraints:** Gate and up must use matching formats. Within each shared input group (Q/K/V/attention gate or MLP gate/up), either all projections use FP8 with the same input scale or none use FP8. Otherwise the fused runner raises `layer_quant.UnsupportedRecipe`; use `ref.ReferenceTarget` for unfused verification.

## B200 Step Benchmark

In a December 2026 run on a B200, useful BF16 matrix bandwidth reached **about 83% of the nominal 8 TB/s** for a batch-1 greedy step with a 63-token prefix and 16-token verification. The [benchmark](../../src/mega_decode/glimmer/bench.py) counts matrix bytes — including repeated uses of the vocabulary head and assistant K/V weights — divided by the time for one full step (draft, verify, accept, and cache updates). This is not a DRAM counter, a per-token rate, or a performance guarantee.

To measure on an idle B200-class GPU:

```bash
uv run --locked python -m mega_decode.glimmer.bench
```
