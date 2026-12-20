[← Back to README](../../README.md) · [Usage guide](../usage.md) · [Inside a Glimmer layer](../glimmer-internals.md)

# Muse Glimmer 1.5 30B

`--model glimmer` defaults to BF16. `--precision nvfp4` selects [Meta's NVFP4 checkpoint](#meta-nvfp4-checkpoint). Speculative decoding downloads the matching DFlash-2 assistant. The links below pin the exact Hub revisions; sizes are approximate downloads, not GPU memory requirements.

| Precision | Target | DFlash-2 assistant |
| --- | --- | --- |
| `bf16` | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) (59.6 GB) | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) (5.5 GB) |
| `nvfp4` | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) (17.4 GB) | [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43) (1.9 GB) |

The loader skips either target's vision tensors. With `--checkpoint DIR`, omit `--precision`: `DIR/config.json` determines the target format, and a local `DIR/assistant/` takes precedence over the Hub assistant. Otherwise a target whose quantized text projections are all NVFP4 gets the NVFP4 assistant and any other target (BF16, or with any FP8 projection) the BF16 one. Use `--backend megakernel` to run without an assistant.

## Local Checkpoints

With `--checkpoint DIR`, the loader checks the target metadata and, for speculative decoding, any local `assistant/` before loading weights or downloading a missing assistant. It checks the tokenizer vocabulary after resolving the assistant but before loading target weights. Target-only decode ignores `assistant/`. The checks:

- **Glimmer 1.0 is rejected.** A target whose `text_config` has the 1.0 signature (hidden size 6656, 52 layers, 131,072 positions, no `pad_token_id`), or whose chat template takes `reasoning_strength`, fails with "Muse Glimmer 1.0 is not supported; use Muse Glimmer 1.5 …". So does an `assistant/` whose `architectures` names `MuseGlimmerAssistantModel` rather than a DFlash-2 draft model. Any other template that does not take `reasoning_effort` is refused too; a checkpoint that ships no template passes this check.
- **Capacity:** `--max-len` may not exceed the target's `text_config.max_position_embeddings` ("DIR holds up to N positions") or the assistant's.
- **Assistant:** a local `assistant/` must be a valid DFlash-2 configuration whose block size covers `--verify-tokens` and whose hidden size, vocabulary, mask token and tapped layers fit the target. A downloaded assistant gets the same check.
- **Tokenizer:** every id the tokenizer can produce must be below the embedding's `vocab_size`, since the device does not bounds-check token ids.
- **Precision:** only the text projections the loader reads count: `nvfp4` if every quantized one is NVFP4, `fp8` if any is FP8, otherwise `bf16`. Recipes for other modules, such as the vision tower, are ignored.

## Common Invocations

```bash
uv run --locked mega-decode --model glimmer pi
uv run --locked mega-decode --model glimmer serve
uv run --locked mega-decode --model glimmer --precision nvfp4 serve --max-len 262144
```

- **Reasoning effort:** `--reasoning-effort` accepts `low`, `medium`, `high` (default), or `xhigh`. Glimmer has no reasoning-off mode.
- **Context:** The cache defaults to 131,072 tokens. Set `--max-len` after the command for up to 1,048,576 tokens (the pinned checkpoints' `max_position_embeddings`), subject to available GPU memory.
- **Verification width:** The default is `16`; use `--verify-tokens` to pick `2` to `16`. A smaller width reduces target work, though [DFlash-2](../../src/mega_decode/glimmer/dflash.py) still processes all 16 positions. Both assistants use grouped dynamic convolutions and a low-rank candidate selector that scores each candidate in the context of its predecessor. They share the target's token embeddings and vocabulary head.
- **KV cache:** `--kv-cache` (before the command) is `auto` (default), `bf16` or `nvfp4`. `auto` is `bf16` for now; `nvfp4` needs the NVFP4 checkpoint and stores its full-attention layers in [NVFP4](#nvfp4-kv-cache). A local checkpoint with any FP8 text projection, or no quantized text projections, cannot use `--kv-cache nvfp4` ("nvfp4 needs NVFP4 weights, and this checkpoint's text projections are fp8", or `bf16`). The pinned checkpoint's mixture of W4A16 and W4A4 is supported.
- **Warm-up:** Startup compiles every kernel the backend lists and runs a full 2,048-token prefill chunk, a 15-token resumed suffix past the sliding window, a one-token continuation and the first-token selection (greedy argmax or sampling) before it accepts a request. Spark W4A4 also warms 17 rows for the intermediate MLP tile when the full chunk reaches 1,024 rows. On SM100 and SM103 the loading thread prepares both [FA4 variants](#prefill-attention) and records [one prefill graph per cache slot](#captured-prefill) for the pinned checkpoints. At width 16 on B200-class GPUs, the worker can replay prefill during decode compilation without touching the compiler or disk cache. Both finish before decode graph capture. The logged warm-up time then includes kernel preparation, so do not add the two times. Ctrl-C interrupts compilation but waits for any running prefill warm-up before releasing its KV pages. This can take the remainder of a full prefill warm-up. A second Ctrl-C interrupts the join and can release KV pages while the worker is still writing to them. No request compiles a Triton, FA4 or Warpdrive prefill kernel or looks one up on disk afterwards; [measured startup and first-request times](#warm-up-timings) are below. With dynamic [`--paged-kv`](../usage.md#streaming-http-server), prefill warm-up backs the startup chat's first `min(--max-len, 2064)` positions (2,048 + 15 + 1) before writing them. Batch slots are allocated afterwards and grow on demand.

## What a Speculative Step Launches

At the default width a step drafts 15 tokens after the current one, verifies the block of 16 with the target, then commits the target's features for the block to the assistant's cache. Target-only decode (`--backend megakernel`) runs only the two target stages, on one token.

| Stage | Launches | Kernels |
| --- | --- | --- |
| Draft: 5 denoising layers | One cooperative launch per layer | [Chosen per device and batch](#drafter-layers); otherwise PyTorch and Triton |
| Draft: head | On the fused route, one top-16 launch and one cooperative selector launch | [Chosen per device and `lm_head` format](#drafter-head) |
| Target: 52 layers | One cooperative launch per layer | [Packed, mixed or portable layer](#bf16-decode-vs-prefill) |
| Target: head | Final RMSNorm, then the vocabulary projection | At width 16 on a B200-class GPU (solo or up to four slots), [`VocabHead`](../../src/mega_decode/glimmer/head_sm100.py) for an NVFP4 `lm_head`; otherwise the Triton NVFP4 projection for an NVFP4 `lm_head` and a PyTorch projection for a BF16 one |
| Commit | Two launches for the whole block | [`CommitContext`](../../src/mega_decode/glimmer/mlp.py) projects the tapped target features and normalizes them; [`CommitKV`](../../src/mega_decode/glimmer/commit_kv.py) writes K and V of all five assistant layers (and of every batch slot) |

A CUDA graph replays the whole step. For solo greedy decode at width 16 with the pinned checkpoints on a B200-class GPU, [the draft entry](../../src/mega_decode/glimmer/block.py) embeds the anchor and masks and writes the block positions in one launch. The target entry embeds the anchor and drafts and applies input RMSNorm in one launch. The draft has **no** separate input RMSNorm. Each head still takes a separately normalized input.

The solo greedy target uses a lookup table for the four BF16 softcap roundings. The NVFP4 head writes partial winners directly; a BF16 projection takes one extra launch to produce them. [One CTA](../../src/mega_decode/glimmer/head_sm100.py) merges the winners, accepts the matching prefix and advances the token and position. The batched NVFP4 head shares the projection across slots, then launches the same winner CTA once per slot. No Inductor graphs are needed for this step. Sampling still uses full target logits and draws noise.

This gives 67 launches for solo NVFP4 greedy decode: 52 target layers, 5 drafter layers, 2 heads, the selector, 2 commit kernels, 2 entries, 2 final norms and the winner reduction. The [GB300 step benchmark](#step-benchmark) predates this fusion: a profiled replay then launched 73 kernels when greedy and 100 when sampling.

### Drafter layers

`layer.draft_fast_path` decides whether the five denoising layers run as [one launch each](../glimmer-internals.md#the-dflash-2-draft-layer):

| Histories | GPU | Denoiser |
| --- | --- | --- |
| One (solo) | B200-class (SM100 or SM103 with 148+ SMs), 30B assistant shapes | BF16 assistant: [`DraftKernel`](../../src/mega_decode/glimmer/draft_sm100.py). NVFP4 assistant (all seven projections W4A16): [`W4DraftKernel`](../../src/mega_decode/glimmer/draft_sm100_quant.py). Both use a fixed 144-CTA grid. |
| One (solo) | Any other CUDA GPU the layer geometry fits | The portable [`LayerKernel`](../../src/mega_decode/glimmer/layer.py) draft specialization: eight compute warps and one weight loader per CTA, phases separated by grid barriers |
| 1 to 4 batch slots | B200-class | BF16: [`BatchDraftKernel`](../../src/mega_decode/glimmer/draft_sm100_tmem.py). NVFP4: `W4DraftKernel` with one 16-row block per slot. |
| Batch slots | Any other GPU, or more than 4 slots | [`denoise_blocks`](../../src/mega_decode/glimmer/dflash.py), the PyTorch and Triton path |
| Any | CPU, or a checkpoint whose block size, convolution groups, head or tile geometry the kernels do not cover | `denoise_blocks` |

Even on a B200-class GPU, a batch whose per-layer assistant K/V tensor reaches `2**31` elements falls back to `denoise_blocks` without disabling batching. At width 16 this includes two slots of 1,048,576 positions or four of 524,288.

Portable batches stay on the PyTorch path because the portable kernel measured slower than it at four slots on a GB300 ([timings below](#drafter-layer-timings)).

### Drafter head

After the final RMSNorm, the 15 draft rows go through the shared `lm_head` and the candidate selector:

| GPU | `lm_head` | Route |
| --- | --- | --- |
| B200-class | NVFP4 | [`VocabHead.topk`](../../src/mega_decode/glimmer/head_sm100.py) keeps the best 16 raw scores of each CTA's strip of the vocabulary instead of writing logits, then one cooperative [`DraftSelector`](../../src/mega_decode/glimmer/draft_selector.py) launch merges the strips, scores the 16 × 16 transitions of every row and walks them. A solo greedy proposal is those two launches. Up to four batch slots share one pass over `lm_head`; more slots take one pass each. |
| B200-class | BF16 | Dense `F.linear` logits, PyTorch `topk(16)`, then the same `DraftSelector` launch on a single list |
| GB10, smaller SM100 or SM103 parts, a selector that is not top-16, tiny test configurations | Any | Dense logits and the PyTorch and Triton `CandidateSelector` |
| CPU | Any | `ReferenceDFlash` |

**Selector contract:** The `DraftSelector` kernel defines its own reduction order rather than reproducing PyTorch's. The hidden projection folds eight contiguous K splits in warp order in FP32 and rounds once to BF16; the bilinear scores accumulate in eight FP32 streams by rank modulo 8, folded in order. Neither depends on the number of rows or on the grid.

- Against the PyTorch selector on dense logits, each greedy winner must agree whenever its lead exceeds twice a propagated score bound (4e-6 plus every BF16 midpoint the other reduction order could cross), and each sampled distribution `q` must lie within `1e-6 + bound / (2 · temperature)` of the reference softmax. A random probe through 1,024 rows on a GB300 found a largest `q` deviation of 1.46e-4 and no differing greedy or sampled draft.
- Against itself the kernel is exact: results are bit-identical across grid sizes, repeats and a sequence processed alone or in a batch; `q` has no mass outside the 16 candidates and sums to one within 1e-5; and each sampled token is exactly the winner of racing that `q` against the step's noise, which rejection sampling relies on.
- `q` is a persistent buffer that the launch clears and refills, so it is valid only until the next proposal.

## BF16 Decode vs. Prefill

Glimmer processes prompts in chunks with FlashAttention. During decode, each [target](../../src/mega_decode/glimmer/target_sm100.py) layer runs in a single GPU launch, overlapping weight reads with computation.

- On a **B200-class GPU (SM100 or SM103 with 148+ SMs) with 16-token verification**, the loader [packs target weights](../../src/mega_decode/glimmer/packing.py) in the order the decoder reads them so the decode kernel loads tiles directly. [Prefill](#prefill-replay-and-benchmark) reads those panels in place too. It neither unpacks each matrix for every chunk nor keeps a second copy of the weights.
- **Other widths and GPUs** use the [row-major kernel](../../src/mega_decode/glimmer/layer.py). Both paths use BF16 weights, but differing reduction orders can change logits and replies.

The fixed target first requests 148 CTAs and can retry with 136 if the driver refuses the cooperative launch. GPUs with fewer than 148 SMs start on the portable path, which still uses six stages and split KV on SM100 and SM103 targets. [Hardware coverage](#hardware-coverage) lists which of these paths ran on real hardware.

To inspect the row-major and packed layer schedules with Warpdrive IKET traces, see [Inside a Glimmer layer](../glimmer-internals.md).

### Batched verification

```bash
uv run --locked mega-decode --model glimmer --backend megakernel-spec serve --batch-size 4 --verify-tokens 16
```

On B200-class GPUs, packed BF16 and Meta NVFP4 targets verify one to four independent 16-token blocks in one cooperative launch per layer. Each weight tile feeds 16, 32, 48 or 64 rows. Each slot has its own position, causal mask and cache. The 2,048-token sliding window includes the query itself. Full attention uses the solo verifier's 17-way split from 4,096 committed tokens **per slot**. A short history keeps its unsplit reduction even if a peer is long. One graph handles every mix of lengths.

Other verification widths, smaller GPUs and larger NVFP4 batches use the row-major schedule. Packed BF16 cannot use that schedule; choose `--verify-tokens 8` to load row-major weights for more than four BF16 slots.

## Meta NVFP4 Checkpoint

The target uses ModelOpt `MIXED_PRECISION`:

- Attention projections, `embed_tokens` and `lm_head` use `W4A16_NVFP4` (4-bit weights with BF16 activations). The NVFP4 DFlash-2 assistant also uses `W4A16_NVFP4` for its seven projections per layer; its two convolution projections per layer stay BF16.
- MLP gate, up and down projections use `NVFP4` (W4A4). Both weights and activations are quantized, using the checkpoint's static `input_scale` for activations.
- The KV cache is BF16 by default. The checkpoint was also trained for an [NVFP4 KV cache](#nvfp4-kv-cache) on its full-attention layers.

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 pi
uv run --locked mega-decode --model glimmer --precision nvfp4 --temperature 0 chat
```

For solo verification or up to four slots at width 16 on a B200-class GPU, the [SM100 NVFP4 head](../../src/mega_decode/glimmer/head_sm100.py) fuses greedy target selection into the projection instead of writing full logits. Other widths and GPUs, including GB10 and smaller SM100 parts, use the [portable layer](../../src/mega_decode/glimmer/layer.py) on the same packed weights. Portable and B200 reductions can round differently.

The [SM100 target schedule](../../src/mega_decode/glimmer/target_sm100.py) keeps attention, normalization and the MLP in one launch per layer:

- [Two groups of warps](../../src/mega_decode/glimmer/target_sm100_quant.py) expand NVFP4 weights directly into tensor memory for BF16 tensor cores.
- MLP gate and up share one matrix multiply. Solo, warp 8 reuses the direct-weight ring to stream activations for the down projection. In a batch, warp 9 multicasts all activations, including those for the down projection, to each pair of CTAs.
- In full-attention layers, a separate variant splits the block's keys over 136 CTAs once the block starts at 4,096 or more keys: 8 units (a K/V head and 4 tokens) times 17 splits of 32-key tiles. Each split keeps its own FP32 online softmax, and one warp per token and head merges the splits' log2 states. This changes the reduction order, so long greedy continuations can diverge. For a solo conversation the host picks the split stack per graph replay from the block's starting position, the number of keys already cached: a block that starts at 4,095 runs unsplit even though it attends to more than 4,096 keys by its last token. Chat captures a graph for each stack, and builds the split one only when the cache can hold a block starting at 4,096.

**Custom recipe constraints:** Gate and up must use matching formats. Within each shared input group (Q/K/V/attention gate or MLP gate/up), if any projection uses W4A4 or FP8, all must use that format with the same input scale. Otherwise the fused runner raises `layer_quant.UnsupportedRecipe`; use `ref.ReferenceTarget` for unfused verification.

### NVFP4 KV cache

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 --kv-cache nvfp4 serve
```

`--kv-cache nvfp4` stores keys and values of the 13 full-attention layers as NVFP4. The 39 sliding-window layers and the assistant's cache stay BF16. `auto` stays BF16, since the comparison below covers one document per length and is not yet a quality evaluation; nothing else selects NVFP4.

- **Checkpoint validation:** The option is refused unless `config.json` declares ModelOpt quantization and `qat_quantization_spec.json` declares exactly this storage: `format` `nvfp4`, `bits` 4, `element_format` `fp4_e2m1`, `block_size` 16, `block_scale_format` `fp8_e4m3fn` and the K-after-norm, V-as-projected `placement`, each compared with its JSON type; `global_scale`, `axis` and `layer_scope` starting with `unit`, `head_dim` and `global_nope_only`; and `global_nope_layer_indices` equal to the model's full-attention layers, none of which may rotate its keys (`layer_rope_theta` 0). A BF16 checkpoint with a copied spec file is refused too.
- **Storage:** Each 16-channel block of a head takes eight bytes of E2M1 codes and one E4M3 scale byte, with a unit global scale: 288 bytes per token and layer for K and V together, against 1,024 in BF16. At the default 131,072 tokens a history takes 5.73 GB instead of 6.98 GB (18% less), because the sliding layers still allocate every row in BF16.
- **Kernels:** The format is a compile-time choice: the portable, batched and B200 target kernels each have a `_kvnvfp4` variant that quantizes the BF16 row it would have stored and decodes cached rows in registers. The BF16 kernels' PTX is unchanged. Attention over an NVFP4 cache is bitwise equal to the BF16 kernel run on the decoded cache; replies can still differ from a BF16 cache, which holds unquantized rows. Prefill dequantizes one layer's prefix at a time into a BF16 workspace.
- **Serving:** Batch slots use the solo cache's format, and [`--paged-kv`](../usage.md#streaming-http-server) pages code and scale planes like BF16 rows. A shared 8,192-token checkpoint shares only the BF16 layers' pages; the NVFP4 planes are copied.

**Speed (GB300, SM103, 152 SMs):** the target's 16-token verification pass on the real NVFP4 checkpoint over a random synthetic history. BF16 and NVFP4 caches replay as CUDA graphs interleaved in one process: median of 30 alternating rounds of 20 replays. "Context" counts the cached keys including the block, so the 4,096 row's block starts at 4,080 and runs unsplit, while the other two start past 4,096 and run the [split stack](#meta-nvfp4-checkpoint). Lower is better.

| Context | Pass, BF16 → NVFP4 (ms) | Change | One full-attention layer, BF16 → NVFP4 (µs) |
| --- | --- | --- | --- |
| 4,096 (unsplit) | 5.37 → 5.38 | +0.0% | 115 → 112 |
| 32,768 (split) | 6.44 → 6.25 | −3.0% | 185 → 171 |
| 131,072 (split) | 9.63 → 9.37 | −2.6% | 429 → 412† |

Source: the change that became `7d8f877`, which makes the W4 kernels of an NVFP4 cache prefetch their own instructions at entry, measured in a build whose kernels match that commit apart from their names. Only passes with no other process on the GPU are used. † was profiled after another user's job had started there. Two reruns of `7d8f877` itself shared the GPU with that job, which doubled the pass times, so they confirm only the per-layer device times: 115–116 → 112, 186 → 173–174 and 430–431 → 416 µs. Before the change, NVFP4 took 5.48 ms at 4,096 (+1.9%). The harness is not in the repository.

**Quality:** the real NVFP4 checkpoint teacher-forced on this repository's text for 129 steps through the one-token decode kernels, comparing next-token distributions of a BF16 and an NVFP4 cache holding the same prompt. This is one document per length, not a benchmark suite. It was measured on a GB300 on the NVFP4 KV change before it merged in `26b7fd3`, with a script that is not in the repository, and has not been repeated since.

| Prompt tokens | Mean KL (max) | Same top token | Mean NLL, BF16 → NVFP4 |
| --- | --- | --- | --- |
| 8K | 0.017 (0.21) | 95.3% | 1.084 → 1.105 |
| 32K | 0.0056 (0.14) | 98.4% | 0.155 → 0.159 |
| 120K | 0.028 (0.31) | 93.8% | 1.392 → 1.395 |

With either cache the kernels stayed within a mean KL of 0.003 to 0.019 of the PyTorch oracle on the same history.

### NVFP4 rounding contract

The NVFP4 KV cache of the full-attention layers (`--kv-cache nvfp4`) and the W4A4 activations quantize each 16-value block with two IEEE FP32 divisions, each rounded once to nearest even:

```
scale = E4M3(div.rn(max |x|, 6))    saturating at 448
code  = E2M1(div.rn(x, scale))      saturating at ±6
```

For the KV cache `x` is the BF16 key (after its norm) or value. For an activation it is the BF16 input times the FP32 reciprocal of the projection's `input_scale`. The host oracles ([`megakernel/kv_cache.py`](../../src/mega_decode/megakernel/kv_cache.py), [`modelopt.quantize_nvfp4_activations`](../../src/mega_decode/glimmer/modelopt.py)) and the device kernels agree bit for bit.

This is the project's own contract, not a copy of one ModelOpt build, whose kernels differ from each other: 0.39.0 divides with Triton's `/` (`div.full`), later code multiplies by `rcp_rn(scale)`, and TensorRT-LLM uses an approximate reciprocal. Against ModelOpt's kernels the codes differ only where the quotient is an exact rounding tie, and then by one adjacent E2M1 code: 42 of 882 KV tie cases, and 2,457 to 2,668 of 79,380 adversarial MLP-activation tie cases across the checkpoint's 90 distinct input scales. For example, with scale 0.46875 the value 2.34375 is exactly 5 scales and rounds to the even code 4.0 here, to 6.0 there.

## Hardware Coverage

Glimmer 1.5 support was developed and run on GB300 (SM103, compiled for `sm_103a`). Those GPUs report 152 SMs, so every B200-class path above ran on real hardware there: the packed and mixed targets with and without split keys, the 136-CTA grids, the one- to four-slot batched targets and NVFP4 vocabulary head, the fused heads and selector, the fixed-grid drafter layers, the commit kernels, the BF16 and NVFP4 prefill GEMMs and the NVFP4 KV cache. The row-major layer kernel ran there too, for other widths and for batches, with its SM100 settings (six ring stages, split KV). The portable drafter kernel ran on GB300 only where a test or benchmark forced it.

On DGX Spark (GB10, SM121), the NVFP4 pair ran with the portable target and drafter, dense vocabulary logits, selector and commit kernels. For 16-token verification the target loads NVFP4 scales before waiting for each weight stage. Both vocabulary projections use 16 words per tile and a K step of 512.

In a local A/B harness (not included in the repository) against `d0fb764`, these changes reduced the median Spark step from 89.09 to 87.32 ms at 189 prompt tokens and from 96.40 to 94.72 ms at 8,192. This was one greedy sequence with BF16 KV, from draft through cache updates. Each graph replay reset the token and position to the same prefilled prefix. Timings are the median of 12 alternating rounds of five CUDA-event samples per graph, taking the median within each round. Both heads produced bit-identical logits at both prefixes.

A separate local comparison against `bb29230` isolated the [Spark W4A16 drafter](../glimmer-internals.md#the-dflash-2-draft-layer). For one greedy sequence with BF16 KV, each replay started at position *n* after prefilling *n* tokens. CUPTI confirmed five kernels per layer-stack replay, with the embedding reset outside the timed interval. The five layers took 7.358 → 6.393 ms at 189 tokens and 7.720 → 6.733 ms at 8,192. Whole proposals including embedding, head and selector took 11.048 → 10.083 and 11.412 → 10.419 ms, respectively. Residuals, hidden states, logits, all 15 IDs and KV writes matched bit for bit.

The local harness used PyTorch 2.16.0+cu132, Triton 3.9.0 and CuTeDSL 4.8.1 with a 16,384-token context. Capture the layer stack and full proposal separately, warm each graph five times, then alternate baseline-first and candidate-first rounds. The idle numbers are medians of 10 rounds, each taking the median of five CUDA-event samples per graph. Dividing the original 1,313,095,680 bytes of NVFP4 weights and block scales by the five-layer time gives 84.4% and 80.2% of a measured 243.25 GB/s streaming rate. This is an effective rate, not a DRAM counter. At 8,192 tokens, 9 of 10 rounds met 6.75 ms. With the embedding reset inside the timed interval, a separate comparison measured 6.728 ms idle and 6.986 ms during an offline CPU build.

SM100 (B200, GB200) was checked only by compiling and assembling the PTX offline for `sm_100a`.

## Step Benchmark

```bash
uv run --locked python -m mega_decode.glimmer.bench
```

The [benchmark](../../src/mega_decode/glimmer/bench.py) loads the BF16 checkpoints on a B200-class GPU and times one batch-1 greedy step with 16-token verification (draft, verify, accept, and cache updates) as a CUDA-graph replay at each prefix: its 159-token rendered prompt, then by default 2,048, 8,192 and 16,384 tokens of it repeated. It prefills each prefix, checks the committed tokens against a host loop, and prints the median step time in ms over 8 rounds of 7 replays. `--context N` (repeatable) replaces the repeated prefixes, and `--rounds`, `--iters` and `--seed` set the timing rounds, replays per round and seed; run it on an idle, reserved GPU.

It also prints a "useful BF16 TB/s" figure: matrix bytes — including repeated uses of the vocabulary head and assistant K/V weights — divided by the step time. This is not a DRAM counter, a per-token rate, or a performance guarantee. No result of this benchmark is recorded for Glimmer 1.5.

The following measurements are from a GB300 (SM103, compiled for `sm_103a`, 152 SMs). For Spark timings see [hardware coverage](#hardware-coverage). The GB300 harnesses are not in the repository, so each caption gives the method. Limitations:
- **Tokens per second:** each GB300 server run was either a short `tools.verify real` conversation or shared its GPU with other jobs, so no rate is quoted.

### Whole step

One speculative step with 16-token verification on the real pinned checkpoints, BF16 KV cache, at `3eda285`. Each configuration is one CUDA graph that resets its token and position, so every replay does the same work from a fixed prefilled prefix: median of 120 replays (6 rounds of 20, graph order rotated each round), timed with CUDA events and so excluding host launch latency. Prefix is the number of cached tokens in the solo history or the longest batch slot; successive slots have three fewer cached tokens. Stages are separate graphs of the calls the step makes. Drafter head and selector time is proposal time minus denoising time. Target head time includes embedding and normalization: target time minus layer time and, for batches, minus commit time. These differences use the respective graph medians. Launches are the kernels of one profiled replay. At each solo prefix the replayed step committed the tokens of an eager draft and target argmax. Times in µs, greedy.

| Configuration | Prefix | Step | Drafter: 5 layers, head and selector | Target: 52 layers, head | Commit | Kernel launches |
| --- | --- | --- | --- | --- | --- | --- |
| NVFP4 pair, solo | 64 | 5,397 | 712, 165 | 4,257, 153 | 88 | 73 |
| NVFP4 pair, solo | 2,048 | 6,278 | 772, 165 | 5,089, 135 | 88 | 73 |
| BF16 pair, solo | 64 | 9,347 | 1,080, 481 | 7,265, 395 | 108 | 90 |
| BF16 pair, solo | 2,048 | 10,341 | 1,138, 488 | 8,187, 406 | 108 | 90 |
| NVFP4 pair, 4 slots, portable target | 64 | 25,092 | 919, 242 | 23,145, 519 | 228 | 109 |
| NVFP4 pair, 4 slots, portable target | 2,048 | 27,152 | 1,166, 236 | 24,941, 522 | 225 | 109 |

- **Sampling** adds about 0.2 ms: 5,620 and 6,480 µs for the solo NVFP4 pair (100 launches), 9,537 and 10,530 µs for BF16 (115), 25,309 and 27,389 µs for four slots (127).
- **Shared GPUs:** other processes held memory on both GPUs during these runs. The six round medians of each step above differ by at most 0.8%. Left out because theirs differed by 29% to 170%: the NVFP4 KV cache step at `be5c0a3` and the BF16 width-8 batch at `3eda285`.
- **BF16 batches** needed a width below 16 before [batched verification](#batched-verification). One run at `f4bd506`, before the commit kernels were retuned, measured a four-slot width-8 step at 16,799 µs after a 2,048-token prefix (round medians within 0.2%; the 64-token case spread by 19% and is left out).
- **Before the portable W4A4 layer was fixed** (`5ec366b`), the four-slot NVFP4 step took 209.1 and 211.6 ms at `4fbd0fe`, measured the same way on a reserved GPU.

### Shared target weights

The same pinned NVFP4 pair and BF16 KV cache with the fixed-grid `tcgen05` batch target and NVFP4 vocabulary head, in µs. The measured build had the same NVFP4 target PTX as this change on `511ba38`, before `3390de6` and `7dde4d1`. Same prefix and timing method as above, but 40 replays (4 rounds of 10) per graph. The GPU was shared; the round medians of the steps shown differed by less than 0.3%. These are separate runs from the portable results, not a simultaneous comparison.

| Slots | Longest prefix | Greedy step | Sampled step | Target: 52 layers |
| --- | --- | --- | --- | --- |
| 2 | 64 | 6,059 | 6,258 | 4,746 |
| 2 | 2,048 | 7,072 | 7,267 | 5,663 |
| 2 | 32,768 | 10,106 | 10,294 | 8,689 |
| 4 | 64 | 7,293 | 7,539 | 5,705 |
| 4 | 2,048 | 9,496 | 9,727 | 7,619 |
| 4 | 120,000 | 31,257 | 31,516 | 29,406 |

The table predates the per-slot winner CTA. A profiled replay of the new step on `8df9c9c` plus this change (same pair, 64 keys in the longest slot, shared GB300) launched **80 kernels for two slots and 82 for four** when greedy, down from 90. Sampling still launched 109 in both cases. Counts exclude copies and memsets.

For **packed BF16**, the previous alternative was to run the conversations serially. With the pinned BF16 pair and BF16 KV on a shared GB300, before `3390de6` and `7dde4d1`, one four-slot greedy step took **11.55 ms vs 37.35 ms** for four serial solo steps at 64 cached tokens per slot, and **20.03 ms vs 61.13 ms** at 32,768. These are CUDA-event medians of eight alternating rounds of nine graph replays, including token and position reset. All slots used the same prefilled prefix. Another job shared the GPU throughout; a second was present at 32,768, where the batch round medians ranged from 19.50 to 45.74 ms. These are comparisons, not idle-GPU latency estimates.

At **120,000 keys per slot**, the four-slot **Meta NVFP4** pair with BF16 KV on `7dde4d1` plus the batched target was compared with four serial solo steps and with the portable batch, in alternating rounds of five replays while another user's job held the same GPU. The replays fell into two groups, and all three paths slowed in the same rounds. Undisturbed, a batch step took 31.2 to 31.3 ms (the table's 31,257 µs), four serial steps about 38.8 ms and the portable batch about 56.1 ms; the batch was the fastest in each of the three rounds where all three were undisturbed. Slowed replays took about 73.5 ms, 75 to 95 ms and 95 to 122 ms. The medians mix the two groups (73.54 ms vs 57.61 ms serial over six rounds, then 73.50 ms vs 94.53 ms serial and 121.60 ms portable over twelve), so they do not compare the paths.

A fixed one-slot batch is not the solo graph. At 64 tokens the eight-round comparison took 9.80 vs 9.33 ms (fixed vs solo) for BF16, and 5.81 vs 5.36 ms for NVFP4 on another GB300 shared with two processes. In automatic mode a single 64-token reply to a 64-token prompt used 29 solo graph replays for BF16 and 19 for NVFP4, with no batch replays. An explicit `--batch-size` instead selects a fixed graph.

### Portable and batched target layer

At `5ec366b`, the row-major [layer kernel](../../src/mega_decode/glimmer/layer.py) ran the NVFP4 target at verification widths below 16, on GPUs without the fixed grid, and for every batch. Until that commit it quantized each W4A4 projection's input again for every output tile; it now quantizes each shared input once. One layer of the pinned NVFP4 checkpoint (layer 0, seeded synthetic K/V, 64 cached tokens in the first history, three fewer in each successive slot) as a CUDA graph, median of seven alternating rounds of 21 launches, in µs. "W4A16" runs the same packed weights without activation quantization, and "BF16" the same weights expanded to BF16.

| Rows | Before | After | W4A16 | BF16 |
| --- | --- | --- | --- | --- |
| 8, solo | 460 | 152 | 145 | 188 |
| 16, solo (portable forced) | 851 | 187 | 181 | 210 |
| 32, batch | 1,852 | 253 | 280 | 261 |
| 64, batch | 3,905 | 423 | 458 | 411 |

Another user's GPU context was resident during this run; its medians agreed with earlier runs on an idle GPU. Outputs, feature taps and K/V were bitwise identical before and after on real weights.

### Drafter layer timings

All five denoising layers on a GB300 with the pinned assistants, a prefix prefilled by the real target and 16-token noise blocks: CUDA-graph replay, median over six alternating rounds of 31 replays, in µs. Each cell is the kernel / the PyTorch and Triton path it replaces.

| Assistant, histories | 63-token prefix | 2,112-token prefix |
| --- | --- | --- |
| BF16, solo | 1,069 / 1,564 | 1,130 / 1,818 |
| BF16, 4 batch slots | 1,133 / 1,611 | 1,415 / 1,867 |
| NVFP4, solo | 709 / 1,569 | 767 / 1,700 |
| NVFP4, 4 batch slots | 883 / 2,507 | 1,127 / 2,640 |

Both sets were measured on the drafter kernels before they merged in `8598473`. The NVFP4 rows are of the final `W4DraftKernel`, on a shared machine (load average 40 to 60); a second run on another GPU agreed within 1.3%. The [whole-step](#whole-step) drafter column, which adds the embedding and final norm, agrees with the three rows it covers.

The portable kernel, forced on the same GB300 (not a measurement of a GB10 or a smaller SM100 GPU), from the same BF16 run and an earlier NVFP4 one: solo BF16 1,392 / 1,566 and 1,540 / 1,817; solo NVFP4 1,423 / 1,447 and 1,517 / 1,698; four BF16 slots 2,520 / 1,738 and 3,237 / 1,870, which is why portable batches keep the PyTorch path.

### Drafter head and commit timings

GB300, synthetic inputs at the checkpoint's shapes, CUDA-graph replay medians in µs.

| Launches | 1 history | 4 batch slots |
| --- | --- | --- |
| Top-16 NVFP4 head, 15 rows per history | 121 | 208 |
| Head and greedy selector | 154 | 235 |
| Head and sampling selector | 169 | 247 |
| `CommitContext`, 16 rows per history, BF16 assistant | 73 | 191 |
| `CommitContext`, 16 rows per history, NVFP4 assistant | 59 | 158 |
| `CommitKV`, 16 rows per history, BF16 assistant‡ | 35 | 76 |
| `CommitKV`, 16 rows per history, NVFP4 assistant‡ | 30 | 63 |

- **Head rows:** medians of five alternating rounds, measured on the selector and batched-head change before it merged in `4fbd0fe`. The [whole-step](#whole-step) head and selector on real checkpoints agrees: 165 µs solo, 236 to 242 µs for four slots.
- **Commit rows:** at `edf1cf5`, after the context projection's work items were bounded and each K/V head was split over a cluster of CTAs. Median of six alternating rounds of ten timed replays, four calls per replay, on reused buffers. The `CommitContext` runs had the GPU to themselves.
- **‡** Another user's process ran on the GPU for every `CommitKV` timing, so read these as an interleaved comparison with the kernel they replaced (48 and 110 µs BF16, 53 and 120 µs NVFP4), not as absolute latencies. The cluster split is used on a B200-class GPU with the 30B assistant's shapes for up to 32 rows in total, or four or more slots with up to 64; other cases keep one CTA per slot and head.

### Captured prefill

On SM100 and SM103, both pinned checkpoints replay **one CUDA graph per cache slot** for every nonempty prompt chunk, including a one-token resume. This removes per-layer Python dispatch, not kernel launches on the device. [Binding](../../src/mega_decode/glimmer/prefill.py) records the same [target forward](../../src/mega_decode/glimmer/ref.py) and [DFlash context commit](../../src/mega_decode/glimmer/dflash.py) that run uncaptured. Startup reports `Glimmer prefill: captured` or the reason for running uncaptured: for example missing FA4, unsupported shapes or a projection without a device-count implementation. A custom projection that needs `F.linear` at the actual row count is not silently padded.

- The host uploads the chunk and `[start, live]`. Device operations form absolute positions, separate target and draft angles, FA4 offsets and the final row index. The graph runs at a fixed capacity of 2,048 queries. Embedding, projections, row operations and [cache appends](../../src/mega_decode/glimmer/prefill_kv.py) read the live count. An NVFP4 append decodes the prefix and the new codes into one layer's BF16 workspace without writing below `start`.
- ATen copies whole residual planes for the taps; the draft consumes only live rows. ATen also gathers and normalizes the last live residual, applies the BF16 head or calls the Triton NVFP4 head, and softcaps the logits. Each slot returns a clone, so a later replay cannot change an earlier result. A zero-live priming launch changes no target or draft cache row; no request can submit an empty chunk.
- Each graph holds its slot's virtual cache addresses. Page moves and shared read-only prefixes keep those addresses. The scheduler must back the writable suffix before replay. Narrower batches use the widest batch's slots. Solo and batch share intermediate storage when the target and assistant weights, KV format and executor stream match. This also works without an assistant. A binding rejects concurrent host submissions; different streams get separate bindings.

At 131,072 positions, the binding and one slot's logical buffers total about **390 MB with BF16 weights / 418 MB with NVFP4**, excluding graph-pool temporaries, model weights and histories. NVFP4 KV still needs a 134 MB BF16 materialization per cache allocation, shared across its slots. On a 152-SM GB300, the solo CUDA allocator's live bytes after load rose by 384 / 407 MB vs the eager driver; peak allocated bytes during load **fell** by 116 / 133 MB. These are single fresh-process comparisons with BF16 KV, not total device memory. The control was the pre-rebase BF16 projection change on `8857f71`, with datacenter kernels identical to `85e5536`. Automatic batch sizing uses free memory after solo load, and history budgets use free memory after capture.

### Prefill attention

[Target prefill](../../src/mega_decode/glimmer/prefill.py) uses FlashAttention-4 (FA4) on SM100 and SM103. Glimmer chat still requires [supported decode hardware](#hardware-coverage). On other GPUs, including GB10, or if importing FA4 raises `ImportError` or `OSError`, prefill keeps PyTorch's `varlen_attn`. Startup reports the choice and, for fallback, the GPU capability or import error. Other failures, including a compile or launch failure while preparing FA4, stop startup. The [reference forward](../../src/mega_decode/glimmer/ref.py), DFlash and decode do not switch.

The pinned FA4 4.0.0b44 public varlen call cannot write to a supplied output, so prefill calls its `_flash_attn_fwd(out=...)` directly and checks the version at bind time. Each call allocates one array of 128-byte V tensor maps in the graph pool. The kernel rewrites each CTA's map on device from the sequence end, so a shorter replay excludes stale V rows. Capture counts the one-row ATen tail separately and checks that the remaining allocations match the FA4 maps. Activating FA4 in PyTorch replaces ATen kernels process-wide, including calls from Qwen4, DFlash SDPA and other threads. With `seqused_k`, PyTorch also prefers cuDNN for full causal attention. In an isolated GB300 test with 2,048 queries and keys (the `5fd0681` attention call with FA4 installed), the activated PyTorch call took 162 µs of host time versus 78 µs direct, repeated 52 times per chunk. These are median enqueue times over nine rotating rounds of five calls on fixed inputs, with no other GPU process observed.

All layers share device offsets `[0, rows]` and `[0, end]`. FA4 sees full-capacity K/V and visits only live tiles, including for the 2,048-token sliding window. Keeping the key origin fixed and using one KV split made the same inputs bitwise invariant to chunk boundaries in tests. Clipping the sliding prefix changed rounding and saved at most about 1 µs of graph time on the 982-row tail. **Attention alone does not guarantee whole-model split invariance.** Graph priming loads or compiles both FA4 kernels, full and sliding: head dimension 128, 32:2 GQA and BF16 even for an NVFP4 cache. A fixed query bound and disabled scheduler metadata avoid specializing on short suffixes (under 16 rows). See [installation and caching](../development.md#glimmer-prefill-dependency).

#### Numerical comparison

On a 152-SM GB300, the same 982 real query rows after a 30,720-token prefix gave FA4 vs stock relative L2 of 0.00110–0.00113 on full layers and 0.00080–0.00082 on sliding layers, max absolute difference 0.0625. Stock was slightly closer to FP64 on all 52 layers of both checkpoints: on full layers relative L2 was 0.00166 vs 0.00170 with BF16 weights and 0.00170 vs 0.00174 with NVFP4 weights.

The table compares each change with stock: final-logit relative L2 / max absolute difference / first divergent greedy token (one-based; — means all 256 matched). The control changes only stock chunking, feeding the first 15 tokens separately. BF16 KV, high reasoning effort, width-16 DFlash. The first token was unchanged throughout.

| Weights / prompt tokens | FA4 | Stock split after 15 |
| --- | --- | --- |
| BF16 / 169 | 0.005 / 0.30 / 242 | 0.006 / 0.41 / — |
| BF16 / 2,048 | 0.018 / 1.30 / 158 | 0.010 / 0.75 / 140 |
| BF16 / 31,702 | 0.019 / 0.84 / 253 | 0.024 / 0.97 / — |
| NVFP4 / 169 | 0.039 / 2.19 / 27 | 0.069 / 4.31 / 25 |
| NVFP4 / 2,048 | 0.066 / 3.72 / 130 | 0.082 / 5.27 / 69 |
| NVFP4 / 31,702 | 0.170 / 7.72 / 102 | 0.072 / 4.41 / 207 |

Across 24 paired prompts (eight each of chat, code and long documents; 169–31,702 tokens), no systematic change in committed tokens per DFlash step was apparent. Each arm generated 256 greedy tokens per prompt. First tokens agreed on all 48 pairs; entire outputs matched on 4/24 BF16 and 0/24 NVFP4 pairs. Each prompt has equal weight; intervals resample the 24 paired differences 20,000 times. This measures acceptance, not answer quality.

| Weights | Mean stock → FA4 | Paired difference ± SD | 95% bootstrap interval |
| --- | --- | --- | --- |
| BF16 | 3.722 → 3.731 | +0.009 ± 0.277 | −0.100 to +0.119 |
| NVFP4 | 3.580 → 3.597 | +0.016 ± 0.414 | −0.147 to +0.180 |

### Prefill rows

On SM100 and SM103 the [Warpdrive row kernels](../../src/mega_decode/glimmer/prefill_rows.py) run for every chunk length. GB10 uses the same kernels for chunks of at least 16 tokens. Shorter chunks, including the final remainder of a long prompt, keep the eager reduction order on GB10. The reference forward and decode commits keep the eager operations.

Projections read the second word of the binding's device `[start, live]` descriptor and FA4's offsets come from both. The row kernels leave everything beyond `live` untouched. Target frequencies, positions, phase and BF16 angle buffers occupy **1,065,216 bytes** per binding, independent of the context limit. DFlash has a separate phase and angle table.

In addition to the embedding and uncentered norms, four binaries make 209 row launches per 52-layer chunk on the grouped route: two single centered norms, 103 paired norms, 52 Q/K norms with scale and optional rotation, and 52 sigmoid gates. An MLP that cannot use the paired drain adds a separate SwiGLU launch. A paired norm returns **both** the residual after the BF16 add, which DFlash can tap, and the next normalized input. Rotation rounds both products to BF16 before adding, using real BF16 conversions to preserve NaNs.

**Uncentered RMS.** On the captured route, input and draft context norms use the same reduction tree as a chunk of at least 16 rows, even on a one-row resume. The draft rounds before applying its weight. No fixture digest changed. On 256 random BF16 inputs each of 1 and 15 rows, 118 of 27,262,976 input norm elements changed by one BF16 ULP vs ATen. On those elements mean absolute error against FP64 went from 0.00218739 to 0.00218748. The same size stress found no changed draft context norm element. On the 24-prompt panel above, all 256 greedy tokens and step counts matched for both checkpoints. The last target norm remains a separate one-row ATen reduction.

**Rounding on GB300.** A row uses the same FP32 reduction tree regardless of its neighbours, position in a chunk or live count. For 16 or more rows this matched the PyTorch operations bit for bit on real activations. Below 16, PyTorch changes trees. On isolated one- and 15-row chunks from both checkpoints with BF16 KV, the maximum difference was one BF16 ULP at a centered norm and 16 after the residual add. Cancellation can amplify the difference: on all the short chunks in the fixture the maxima were one and 64. These are observations, not general bounds.

For those fixture chunks, evaluating each operation on the same inputs against FP64, mean absolute error on the 398 changed norm elements went from 0.001442046 to 0.001442057. On the 97 changed post-add elements it went from 0.003448 to 0.003178. The reference here evaluates the norm and residual sum in FP64 without the intermediate BF16 round.

Fusing rows changed **96 of 416 hashes** in the [fixture](../../examples/glimmer_prefill_gb300.json) relative to `5511523`: all hashes for `1+2048`, `2048+1` and `2048+15` in all four arms. The other 40 cases were identical. Maximum absolute change in the final logits / relative L2 difference, by split:

| Weights / KV | 1+2048 | 2048+1 | 2048+15 |
|---|---:|---:|---:|
| BF16 / BF16 | 1.69 / 1.58% | 0.31 / 0.50% | 0.75 / 1.75% |
| BF16 / NVFP4 | 6.76 / 18.83% | 0.97 / 1.55% | 1.12 / 3.19% |
| NVFP4 / BF16 | 7.93 / 16.05% | 6.66 / 15.81% | 3.19 / 10.22% |
| NVFP4 / NVFP4 | 0.66 / 1.54% | 5.51 / 9.81% | 8.15 / 15.39% |

No first greedy ID changed at a fixed split. With BF16 weights and NVFP4 KV **both** versions picked 486 for `1+2048` and 1574 for `2048+1` (top-two gaps 2.4375 and 0.59375 before, 4.5 and 0.6875 after). With NVFP4 weights and KV the lead of 335 over 1574 narrowed from 0.25 and 0.5 to 0.0625 on both splits.

### Prefill replay and benchmark

Solo chat and batch slots select target attention and shared target/DFlash context projections in [`glimmer/prefill.py`](../../src/mega_decode/glimmer/prefill.py). On SM100 and SM103 both checkpoints use one [Warpdrive GEMM pipeline](../../src/mega_decode/glimmer/prefill_gemm.py) with different weight sources:

- **BF16 target and DFlash context:** TMA reads the decoder's packed target panels directly as an MN-major operand, or row-major weights as a K-major operand for unpacked targets and the assistant. Both feed the same ascending K16 products from shared memory.
- **W4A16 attention and DFlash context:** expand the codes and block scales to BF16 in tensor memory, then accumulate in ascending K16 order.
- **W4A4 target MLP, at every length:** encode the input once for gate and up, then encode the SwiGLU result for down. `MmaMXF4NVF4Op` consumes packed operands in K64 steps, with the plain E4M3 scale planes rearranged inside each CTA. Prefill keeps no second copy of the checkpoint scales. At load, an input-scale mismatch prevents sharing and a sign bit in a weight scale selects BF16 products for that matrix: the native instruction reads unsigned scales. The choice is independent of the assistant. Loading logs the selected projection path.

**Projection groups.** One launch distributes output feature tiles over a grid with a common input. The four attention inputs (Q, K, V and the attention gate) occupy consecutive ranges in this grid, saving three launches per layer, 156 per chunk. Each CTA reads its range's weight and writes the corresponding compact buffer; the weights are not concatenated. A short first strip uses the global tile number for its private activation descriptor, since local tile numbers repeat across ranges. The four destinations borrow the MLP workspace until attention finishes.

The MLP uses the same pipeline with a **paired drain**. Each CTA computes gate, then up. It replays the activation panels, not the activation encoder. Four groups of warps each hold 64 rounded gate values per thread and apply SiLU after releasing the accumulator. BF16 sources have room for two 256-column accumulator stages. Native W4A4 uses 192 columns for scales, so it waits for the first drain before reusing its single stage. The epilogue multiplies the rounded SiLU and rounded up in BF16 and stores only the result in the gate buffer. The existing down encoder and projection consume that buffer. This removes two launches per layer, another 104 per chunk, and the writes and reads of the two intermediate planes. On a GB300 a profiled 2,048-token captured prefill including upload, draft commit, logits and a greedy seed went from 832 to 572 kernels for BF16 and 936 to 676 for NVFP4, excluding copies and memsets.

At load, a missing, mixed or incompatible source leaves that group separate. Unequal gate/up input scales or signed weight scales prevent pairing. Each supported matrix still uses the same pipeline as a one-width group. The startup log reports how many layers use each grouping. The grouped K/V products use wider token strips: bitwise agreement with the narrower individual products is checked on GB300, not assumed across architectures.

All sources accumulate in FP32, apply any NVFP4 tensor scales after the dot product and round once to BF16. The grid covers 2,048 rows for both solo and batched prefill, even when a slot feeds fewer tokens. A device count stops empty tiles and clips activation loads and output stores. BF16 products narrow the last MMA to a multiple of eight rows; native FP4 issues a full final tile. Every chunk length, down to one token, uses the same kernel for each supported matrix. A mixed checkpoint uses the original path for each unsupported projection, including FP8.

**SiLU rounding.** Gate, up, SiLU and their product each round to BF16. The fused SiLU uses fast FP32 exponential and a scaled approximate reciprocal. Its bitwise equality with the separate `Gate` kernel depends on the device and toolchain (`ex2.approx`, `rcp.approx`). On GB300 all 65,536 BF16 bit patterns matched, including nonfinite values and signed zeros. The maximum error against FP64 outside the FP32 exponential overflow tail was 0.789 BF16 ULP. At 16 inputs from −96.5 to −89, both kernels return −0, more than one ULP off but less than 2 × 10⁻³⁷ in absolute error. The [exhaustive device test](../../tests/test_glimmer_prefill_groups.py) allows that absolute error only for these 16 inputs and checks one ULP everywhere else for finite inputs. The grouped kernels ran on GB300, not on exact SM100 or GB200; both datacenter targets passed the offline stack check. They do not run on GB10.

GB10 keeps `F.linear` for BF16 weights and BF16 products for NVFP4. For a W4A4 MLP it fuses SwiGLU and activation quantization in Warpdrive at 16 or more rows, preserving both BF16 roundings. At 1,024 or more rows, its Triton MLP projections reuse each decoded weight tile across 128 rows instead of 64.

**BF16 rounding.** A projection row now has the same bits in packed and row-major storage, independent of the live count, position and neighbouring rows. In contrast, cuBLAS can pick a different reduction order for a shorter input. Matching its 2,048-row result on the measured inputs was empirical, not a requirement. The [projection tests](../../tests/test_glimmer_prefill_gemm.py) bound error against FP64 across all feature tiles and check exact replay, storage equivalence and isolation from poisoned rows. For seven real shapes at 18 lengths on GB300, both paths had the same maximum absolute error (6.51) and maximum error normalized by the product of the two row norms (0.00149). The largest increase in mean absolute error was 0.0222%.

At 169 rows on DFlash FC, cuBLAS split the dot product along K. Its FP32 partial sums were more accurate before rounding: mean absolute error 1.03e−4 vs 3.30e−4 for the 2,048-row nonsplit kernel. Disabling split-K at 169 reproduced the full-chunk result in every element. Warpdrive now uses that order at all lengths. After the BF16 round only 12,928 of 1,124,864 values (1.15%) differed, 11,650 closer with split-K and 1,278 closer without. One cancellation near zero moved from −0.000205 to +0.000133 (FP64 −0.000357).

**NVFP4 rounding.** The activation codes and scales follow the [NVFP4 rounding contract](#nvfp4-rounding-contract) bit for bit. For a given input row the result is independent of its position, neighbours and the number of live rows. The accumulation order changes. The following counts compare GEMMs on identical BF16 inputs from the pre-FA4 prefill, not separate model runs. On a 152-SM GB300, feeding the same real 2,048-row inputs to the old and native GEMMs at each of 52 layers changed 42 of 4,961,861,632 outputs (2 gate, 0 up, 40 down), each by one BF16 ULP and each closer to FP64. Resuming after 2,048 tokens with 1, 15 and 16 new rows changed 0, 3 and 3 outputs respectively, again by one ULP and toward FP64.

**Downstream effects are not bitwise small.** Quantization and attention propagate an early difference. On the 2,048-token repeated benchmark prompt with BF16 KV, relative L2 changes vs the previous prefill were 0.125 in final logits (maximum absolute difference 9.91), 0.306 in K and 0.434 in V. Splitting the previous prefill after 15 tokens instead gave 0.097 (10.92), 0.302 and 0.432 respectively. On 24 prompts with 256 greedy output tokens, every first token matched. The median common prefix vs the previous prefill was 53 tokens with BF16 KV and 48 with NVFP4 KV (split control: 55 and 48.5). Committed tokens per verification step, pooled across prompts and including the bonus, were 3.461 → 3.525 and 3.449 → 3.440 respectively (split: 3.416 and 3.430). This measures acceptance, not answer quality. These comparisons used the pre-FA4 attention path on `68b05f9`.

For cancelling dot products, a tiny absolute error can span many BF16 values. The [seeded random stress](../../tests/test_glimmer_prefill_gemm.py) changed 60 of 54,525,952 outputs, by up to 36 BF16 steps. The 36-step change reduced absolute error from 2.72e-7 to 3.30e-9. One output moved away from FP64 (0.499998 to 0.500002 ULP). With `D = 2^-24 × sum(abs(x_i × w_i))` including the tensor scales, the test allows at most `D` beyond the nearest BF16 rounding error and at most `0.1 D` more error than the previous kernel, per output on these inputs.

Run from the repo root on one reserved 152-SM GB300, with the pinned targets and assistants in the Hugging Face cache:

```bash
gpu-run auto -- uv run --locked python -m examples.replay_glimmer_prefill
gpu-run auto -- uv run --locked python -m examples.bench_glimmer_prefill prefill.json
```

The [GB300 fixture](../../examples/glimmer_prefill_gb300.json) records SHA-256 hashes of the final FP32 logits, all tapped residuals, and every live target and draft K/V plane. Its `src_tree` identifies the recorded source (`git rev-parse HEAD:src`), not the commit that happened to run the recorder. Replay compares the outputs, not the source ID. Replay requires the captured route for each of thirteen prompt splits separately. For both weight formats and both KV formats, `1+2048` and `2048+1` hash identically on every plane, as do `1024+1024` and `2048`. A [CPU test](../../tests/test_glimmer_prefill_rows.py) checks these equalities in the fixture. The FA4 switch changed all 416 hashes across the 52 cases, not necessarily every element. Replay requires FA4, checks the recorded revisions and library versions (including FA4 and CuTeDSL) and uses the stored token IDs. Only pass `--record` to replace the fixture intentionally.

Replacing cuBLAS projections with the BF16 weight sources on `8857f71` changed **80 of 416 hashes**: all hashes for `17`, `1217`, `1+2048`, `2048+1` and `2048+15` in the two BF16-weight arms. The other 42 cases, including both NVFP4-weight arms, were unchanged. The only greedy seed that changed was `1+2048` with BF16 weights and NVFP4 KV, from 486 to 1574, already the seed for `2048+1`.

Maximum absolute change in final logits / relative L2 vs the previous BF16-weight prefill, **not** error against FP64:

| KV | 17 | 1217 | 1+2048 | 2048+1 | 2048+15 |
|---|---:|---:|---:|---:|---:|
| BF16 | 0.25 / 0.56% | 2.20 / 3.49% | 1.53 / 1.68% | 0.84 / 0.91% | 0.48 / 1.21% |
| NVFP4 | 0.44 / 0.96% | 2.97 / 6.16% | 7.44 / 9.86% | 3.58 / 6.58% | 1.14 / 1.85% |

**End-to-end FP64 target.** With BF16 weights and BF16 KV on `8857f71`, relative L2 over all last-token logits vs the FP64 model went from 0.00397 to 0.00743 on a 169-token high-effort prompt. At 2,048 tokens both paths were bitwise identical (0.00957), and both prompts retained FP64's top choice. For eight other prompts truncated to 169 and 512 tokens, plus 1- and 15-token resumes after 2,048 on two of them, Warpdrive was closer in 8 of 20 cases and farther in 12. The after/before error ratio had median 1.05, geometric mean 1.08, range 0.56–2.00. The mean log ratio was 0.079 (naive standard error 0.073 treating the cells as independent, though prompts repeat). This difference is not distinguishable from rounding noise at this sample size; it does not establish equal accuracy.

The first ID returned by CUDA `topk(5)` disagreed with FP64 once after the change and never before. On the `glimmer` document at 512 tokens, top-five overlap fell from four to three. FP64 preferred ID 28 over 37 by 0.00974, compared with maximum absolute errors of 0.148 before and 0.231 after. **Both** BF16 paths tied those logits at 17.0 (zero margin); `topk` returned 28 then 37. Both `argmax` and the `GREEDY` sampler returned 28 on both paths and agreed with FP64 in all 20 cases plus the 2,048-token case.

The benchmark repeats or truncates the first `tools.verify real` prompt at low reasoning effort. Both commands exercise both weight formats with both target cache formats. BF16 weights with NVFP4 KV are a cost control only, **not** a supported serving combination.

The benchmark keeps both checkpoints resident. Use `--length 512 --length 1024 --length 2048 --samples 5` for five samples per short length and arm per round. It reports median synchronized wall ms, range and tokens/s over three warmed rounds, reversing the order each round. It discards a round if another compute PID is observed on the GPU just before or after any sample. This includes upload, every context commit, final logits and a greedy seed, not startup, tokenization or decode. `phase_ms` runs the recorded body uncaptured to sum device activity by the innermost phase of each CPU launch in separate Kineto profiles of the last chunk at 2,048 tokens and at the longest length. Those sums exclude host gaps and are not whole-prompt wall times.

### Prefill timings

**Grouped projections.** On both checkpoints, attention fan-out removes 156 launches from a 52-layer prefill chunk and the paired drain removes another 104. On a 152-SM GB300, a warmed 2,048-token prompt through the greedy seed went from 832 to 572 kernels for BF16 weights and from 936 to 676 for NVFP4. Against `74c28e5` on one GB300 (`sm_103a`, 152 SMs), fan-out and the paired drain together changed the server's prefill time on three greedy prompts with BF16 KV as below, in ms, lower is better. This is the time `Chat.generate` reports, not client time to first token. Medians of eight warmed AB/BA pairs per cell, each version in its own resident process. All 48 pairs were faster and no other compute process was observed on the GPU at sample boundaries. The two changes were not separated: timed alone, each shared the GPU and its paired ranges crossed zero.

| Weights | 169 tokens | 2,048 tokens | 31,702 tokens |
|---|---:|---:|---:|
| NVFP4 | 15.29 → 11.46 | 45.61 → 39.73 | 799.66 → 724.04 |
| BF16 | 22.29 → 18.25 | 79.34 → 74.05 | 1,404.24 → 1,337.43 |

**Captured vs eager at `85e5536`.** Synchronized wall ms, lower is better. Medians of eight warmed AB/BA pairs per cell on one GB300 (`sm_103a`, 152 SMs), with the [benchmark](#prefill-replay-and-benchmark) prompt, 131,072-position caches, both assistants and the greedy seed. Each version ran in its own resident process. Other compute processes appeared at sample boundaries in 12 of the 16 cells; the 2,048-token BF16 KV rows had none. All samples are included. `+1` resumes after a 2,048-token prefix rebuilt outside the timer. BF16 weights with NVFP4 KV are a cost control only.

| Tokens | BF16 / BF16 KV | BF16 / NVFP4 KV | NVFP4 / BF16 KV | NVFP4 / NVFP4 KV |
|---:|---:|---:|---:|---:|
| +1 | 40.02 → 24.57 | 62.13 → 25.02 | 53.69 → 35.95 | 91.29 → 15.33 |
| 169 | 38.71 → 22.55 | 66.72 → 22.89 | 55.45 → 15.63 | 91.80 → 15.28 |
| 2,048 | 81.55 → 79.24 | 85.67 → 79.62 | 48.17 → 45.73 | 75.16 → 45.63 |
| 32,768 | 1,474.98 → 1,450.21† | 1,618.20 → 1,445.14† | 843.68 → 826.32 | 1,550.43 → 820.67 |

† **Not established:** at 32,768 with BF16 weights, paired savings with NVFP4 KV ranged from −390.74 to +363.02 ms. BF16 KV won all eight pairs in this run, but a previous run with the same device kernels ranged from −3.05 to +42.19 ms. All eight pairs were faster in every other cell in this run. The NVFP4 KV comparisons include the fused cache append, not just reduced host dispatch.

**Fused rows vs `4a20733`.** Synchronized wall ms, lower is better. Median of eight warmed pairs per cell, alternating order on one 152-SM GB300 (`sm_103a`), with a 32,768-token cache. The [benchmark](#prefill-replay-and-benchmark) timed the same prompt, weights and caches for each pair. The first three rows resume after 2,048 cached tokens on a second GB300. No other GPU process was seen before or after any sample. The row kernels were faster in 157 of 160 fresh-prompt pairs.

| Tokens | BF16 / BF16 KV | BF16 / NVFP4 KV | NVFP4 / BF16 KV | NVFP4 / NVFP4 KV |
|---:|---:|---:|---:|---:|
| +1 | 96.5 → 65.1 | 122.6 → 90.7 | 71.1 → 35.5 | 95.9 → 61.4 |
| +15 | 99.4 → 66.5 | 127.1 → 93.3 | 74.0 → 37.3 | 101.3 → 63.8 |
| +16 | 95.8 → 64.2 | 122.5 → 90.9 | 71.7 → 36.1 | 96.4 → 61.0 |
| 169 | 97.4 → 66.7 | 124.8 → 99.9 | 74.9 → 38.1 | 100.0 → 70.0 |
| 512 | 100.5 → 67.9 | 129.6 → 95.3 | 76.0 → 38.5 | 101.6 → 67.3 |
| 1,024 | 97.2 → 67.8 | 127.0 → 93.3 | 74.4 → 46.7 | 101.3 → 64.0 |
| 2,048 | 119.2 → 86.5 | 134.5 → 99.8 | 113.4 → 79.7 | 117.5 → 84.4 |
| 32,768 | 1,962.7 → 1,521.7 | 2,471.2 → 1,915.4 | 1,852.0 → 1,377.0 | 2,136.2 → 1,601.6 |

On a 152-SM GB300 (`sm_103a`), switching the `5fd0681` prefill to FA4 reduced BF16 prefill with BF16 KV from 127 to 120 ms at 2,048 tokens, 2,342 to 1,989 ms at 32,768 and 12,926 to 8,756 ms at 131,072. At 32,768 tokens Meta NVFP4 went from 4,859 to 4,472 ms with BF16 KV and 5,007 to 4,613 ms with NVFP4 KV. These are [benchmark](#prefill-replay-and-benchmark) medians over seven alternating warmed PyTorch/FA4 pairs per arm and length, using a 131,072-token cache, with no other GPU process observed at sample boundaries. These measurements predate the Warpdrive NVFP4 projections (`68b05f9`), which reduced NVFP4 totals. Run the [prefill benchmark](#prefill-replay-and-benchmark) for current numbers.

**Native MLP after FA4 and the fused row kernels.** GB300, SM103, 152 SMs, Meta NVFP4 checkpoint and matching assistant. Measured with the Glimmer sources from `87a9bf0` before the FastAPI rebase and the final storage-only reorder. Each entry gives the median synchronized wall time of `GlimmerChatModel.prefill` through the greedy seed, BF16-product MLP → native MLP. Eight alternating pairs on one GPU per comparison after warming both arms. Use the benchmark prompt, repeated or truncated, and a 131,072-token cache. The first three rows resume after 2,048 cached tokens, rebuilt outside the timer; the rest start empty. Only 32,768 with NVFP4 KV had no other process at timing boundaries. Compare arms within each pair, not absolute numbers across runs.

| Tokens | BF16 KV (ms) | NVFP4 KV (ms) |
|---:|---:|---:|
| 1 | 40.53 → 39.95 | 73.85 → 73.41 |
| 15 | 41.20 → 39.94 | 73.52 → 72.30 |
| 16 | 40.87 → 40.18 | 72.43 → 71.88 |
| 169 | 47.68 → 46.87 | 71.25 → 70.65 |
| 512 | 47.46 → 47.62 | 80.00 → 85.02 |
| 1,024 | 48.41 → 47.64 | 77.92 → 73.40 |
| 2,048 | 81.31 → 49.10 | 89.59 → 75.08 |
| 32,768 | 1,417.07 → 860.97 | 1,731.06 → 1,742.06 |

At 2,048 the median paired reduction with BF16 KV was 32.96 ms (8 of 8 faster, range 22.40 to 71.34 ms). With NVFP4 KV it was 13.99 ms (7 of 8, −22.34 to 87.29 ms). The 512-token NVFP4 KV arm regressed. At 32,768, BF16 KV saved 553.27 ms paired (8 of 8), but NVFP4 KV showed no measurable benefit (4 of 8). The latter was host-limited: only 0.1 ms remained after submission on both arms. A pre-FA4 trace counted 1,742 extra device activities per 2,048-token chunk for NVFP4 KV: 1,118 on writes and 624 on reads.

With the Glimmer sources from `87a9bf0`, changing just the MLP on the repeated 2,048-token prompt gave relative logit L2 changes of 0.124 (max abs 11.92) with BF16 KV and 0.106 (9.89) with NVFP4 KV. The full-state and greedy acceptance results above were measured before FA4. The accumulation bounds are empirical; no native FP4 run was made on exact SM100, 148-SM B200, GB200 or GB10.

The following timings are historical.

**Native MLP before FA4 and the fused row kernels.** GB300, SM103, 152 SMs, Meta NVFP4 checkpoint and matching assistant, this change on `68b05f9`. Median synchronized wall ms for `GlimmerChatModel.prefill` plus the greedy seed (upload, all chunks, draft cache writes and final logits included). One warm-up per arm and length, then six alternating rounds (four at 32,768), same GPU per comparison, no other GPU process at timing boundaries. The prompt repeats or truncates the benchmark prompt; cache capacity 131,072. The gains appeared where the device was limiting throughput. At short lengths the host was still submitting the chunk until nearly the last kernel finished.

| Tokens | BF16 KV: BF16 products → native MLP (ms) | NVFP4 KV: BF16 products → native MLP (ms) |
|---:|---:|---:|
| 169 | 84.72 → 85.22 | 109.23 → 109.11 |
| 512 | 84.33 → 85.10 | 110.23 → 111.02 |
| 1,024 | 83.10 → 82.77 | 106.31 → 106.34 |
| 2,048 | 120.64 → 89.00 | 124.39 → 107.86 |
| 32,768 | 2,247.64 → 1,740.19 | 2,394.10 → 2,044.61 |

GB300, real pinned checkpoints and assistants, BF16 KV cache, 131,072-token cache, 2,048-token chunks: one prompt repeated or truncated to each length and prefilled from an empty cache. Median synchronized wall time of three sweeps after a warm-up at that length, including the token upload, every assistant context commit, the last logits and a greedy first token; excluding startup, tokenization and decode. Measured at `afd747a`, before the warm-up change in `4fbd0fe` made the NVFP4 projection kernels' row count a runtime value. An interleaved comparison of that change (ten rounds) put NVFP4 at 89 ms for 512 tokens, 284 ms for 2,048 and 1,157 ms for 8,192, with BF16 unchanged.

| Prompt tokens | NVFP4 (ms) | NVFP4 (tokens/s) | BF16 (ms) | BF16 (tokens/s) |
| --- | --- | --- | --- | --- |
| 512 | 90 | 5,661 | 93 | 5,497 |
| 2,048 | 291 | 7,039 | 126 | 16,316 |
| 8,192 | 1,186 | 6,906 | 523 | 15,651 |
| 32,768 | 4,981 | 6,578 | 2,323 | 14,105 |
| 131,072 | 23,578 | 5,559 | 12,927 | 10,139 |

In that version, NVFP4 prefill expanded the 4-bit weights to BF16 inside every Triton K loop: the MLP projections took 183 ms of the 291 ms at 2,048 tokens.

### Warm-up timings

**Captured vs eager after the BF16 projection change on `8857f71`.** Measured before rebasing onto `85e5536`, with identical datacenter prefill kernels. Process entry through `Listening` on a GB300 (`sm_103a`, 152 SMs), seconds, lower is better. Pinned targets and assistants, greedy, 131,072 positions and BF16 KV. Alternating order, one cold start per version and checkpoint with separate empty compiler and driver caches, then the median of five populated starts in fresh processes. Model files were already local. One other compute process held memory on the same GPU throughout. Single cold pairs do not establish the startup cost precisely.

| Weights | Cold, eager → captured | Populated, eager → captured |
|---|---:|---:|
| BF16 | 58.94 → 63.13 | 9.90 → 9.96 |
| NVFP4 | 53.62 → 69.73 | 8.65 → 8.68 |

With the [fused rows](#prefill-rows) on `4a20733`, process start through the server's `Listening` message took **52.68 s vs 50.59 s** before the change with BF16 weights and **46.97 s vs 56.33 s** with NVFP4. With populated caches the corresponding starts took **10.47 s vs 10.38 s** and **8.38 s vs 9.38 s**. These are single pairs on a GB300 (`sm_103a`, 152 SMs), alternating order, greedy speculative decoding, low reasoning effort and BF16 KV. Cold runs used separate empty Warpdrive, FA4, Triton and driver caches; populated runs reused them in fresh processes. No other GPU process was observed for BF16; one shared the GPU throughout the NVFP4 comparison. These are whole-process times, unlike the historical warm-up breakdown below.

GB300, real pinned checkpoints, 16-token verification, greedy, `--reasoning-effort low`, BF16 KV cache, recorded HTTP requests replayed against a new server process, in seconds. Warm-up is the server's prefill and decode warm-up, excluding checkpoint loading and Warpdrive compilation. The request columns are the prompt processing time the server reports for the first request and for the resumed turn that follows it. Measured on the warm-up change before it merged in `4fbd0fe`, by replaying the requests of a `tools.verify real` conversation; each row with a cold driver cache is a single run with an empty `CUDA_CACHE_PATH` and `TRITON_CACHE_DIR`.

| Checkpoint, disk caches | Warm-up | First request, 1,974 prompt tokens | Resumed turn, 15 new tokens |
| --- | --- | --- | --- |
| NVFP4, Triton and CUDA driver caches cold | 34.80 | 0.28 | 0.09 |
| NVFP4, Triton cold, driver warm | 13.17 | 0.28 | 0.09 |
| NVFP4, both warm | 2.52 | 0.28 | 0.09 |
| BF16, both cold | 39.78 | 0.13 | 0.10 |
| BF16, Triton cold, driver warm | 5.36 | 0.14 | 0.10 |
| BF16, both warm | 3.19 | 0.14 | 0.11 |

Before this warm-up covered those shapes, the same NVFP4 requests compiled seven Triton kernels each and took 4.23 s and 3.34 s with a cold Triton cache.
