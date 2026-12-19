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
- **Warm-up:** Startup compiles every kernel the backend lists, then runs a full 2,048-token prefill chunk, a 15-token resumed suffix past the sliding window, a one-token continuation and the first-token selection (greedy argmax or sampling) before it accepts a request. No request compiles a Triton kernel or looks one up on disk afterwards; [measured startup and first-request times](#warm-up-timings) are below. With dynamic [`--paged-kv`](../usage.md#streaming-http-server), prefill warm-up backs the startup chat's first `min(--max-len, 2064)` positions (2,048 + 15 + 1) before writing them. Batch slots are allocated afterwards and grow on demand.

## What a Speculative Step Launches

At the default width a step drafts 15 tokens after the current one, verifies the block of 16 with the target, then commits the target's features for the block to the assistant's cache. Target-only decode (`--backend megakernel`) runs only the two target stages, on one token.

| Stage | Launches | Kernels |
| --- | --- | --- |
| Draft: 5 denoising layers | One cooperative launch per layer | [Chosen per device and batch](#drafter-layers); otherwise PyTorch and Triton |
| Draft: head | On the fused route, one top-16 launch and one cooperative selector launch | [Chosen per device and `lm_head` format](#drafter-head) |
| Target: 52 layers | One cooperative launch per layer | [Packed, mixed or portable layer](#bf16-decode-vs-prefill) |
| Target: head | Final RMSNorm, then the vocabulary projection | For solo verification at width 16 on a B200-class GPU, [`VocabHead`](../../src/mega_decode/glimmer/head_sm100.py) for an NVFP4 `lm_head`; otherwise the Triton NVFP4 projection for an NVFP4 `lm_head` and a PyTorch projection for a BF16 one |
| Commit | Two launches for the whole block | [`CommitContext`](../../src/mega_decode/glimmer/mlp.py) projects the tapped target features and normalizes them; [`CommitKV`](../../src/mega_decode/glimmer/commit_kv.py) writes K and V of all five assistant layers (and of every batch slot) |

Embedding lookups, normalization and sampled noise draws are separate launches. The solo NVFP4 greedy head uses precomputed softcap ordering; the full-logit path applies softcap separately. A CUDA graph replays the whole step. On a GB300, one profiled replay of a solo NVFP4 step launched 73 kernels when greedy (52 target layers, 5 drafter layers, 2 heads, the selector, 2 commit kernels and 11 small ones) and 100 when sampling; the [step benchmark](#step-benchmark) gives the counts of the other configurations and their source.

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

- On a **B200-class GPU (SM100 or SM103 with 148+ SMs) with 16-token verification**, the loader [packs target weights](../../src/mega_decode/glimmer/packing.py) in the order the decoder reads them so the decode kernel loads tiles directly. Prefill uses PyTorch dense linear layers, so each prompt chunk needs an extra read and write to unpack each matrix; unpacking one at a time avoids keeping another 50 GB of weights on the GPU.
- **Other widths and GPUs** use the [row-major kernel](../../src/mega_decode/glimmer/layer.py). Both paths use BF16 weights, but differing reduction orders can change logits and replies.

The fixed target first requests 148 CTAs and can retry with 136 if the driver refuses the cooperative launch. GPUs with fewer than 148 SMs start on the portable path, which still uses six stages and split KV on SM100 and SM103 targets. [Hardware coverage](#hardware-coverage) lists which of these paths ran on real hardware.

To inspect the row-major and packed layer schedules with Warpdrive IKET traces, see [Inside a Glimmer layer](../glimmer-internals.md).

## Meta NVFP4 Checkpoint

The target uses ModelOpt `MIXED_PRECISION`:

- Attention projections, `embed_tokens` and `lm_head` use `W4A16_NVFP4` (4-bit weights with BF16 activations). The NVFP4 DFlash-2 assistant also uses `W4A16_NVFP4` for its seven projections per layer; its two convolution projections per layer stay BF16.
- MLP gate, up and down projections use `NVFP4` (W4A4). Both weights and activations are quantized, using the checkpoint's static `input_scale` for activations.
- The KV cache is BF16 by default. The checkpoint was also trained for an [NVFP4 KV cache](#nvfp4-kv-cache) on its full-attention layers.

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 pi
uv run --locked mega-decode --model glimmer --precision nvfp4 --temperature 0 chat
```

For solo verification at width 16 on a B200-class GPU, the [SM100 NVFP4 head](../../src/mega_decode/glimmer/head_sm100.py) fuses greedy target selection into the projection instead of writing full logits. Other widths and GPUs, including GB10 and smaller SM100 parts, use the [portable layer](../../src/mega_decode/glimmer/layer.py) on the same packed weights. Portable and B200 reductions can round differently.

The [SM100 target schedule](../../src/mega_decode/glimmer/target_sm100.py) keeps attention, normalization and the MLP in one launch per layer:

- [Two groups of warps](../../src/mega_decode/glimmer/target_sm100_quant.py) expand NVFP4 weights directly into tensor memory for BF16 tensor cores.
- MLP gate and up share one matrix multiply. Warp 8 reuses the direct-weight ring to stream activations for the down projection.
- In full-attention layers, a separate variant splits the block's keys over 136 CTAs once the block starts at 4,096 or more keys: 8 units (a K/V head and 4 tokens) times 17 splits of 32-key tiles. Each split keeps its own FP32 online softmax, and one warp per token and head merges the splits' log2 states. This changes the reduction order, so long greedy continuations can diverge. The host picks the split stack per graph replay from the block's starting position, the number of keys already cached: a block that starts at 4,095 runs unsplit even though it attends to more than 4,096 keys by its last token. Chat captures a graph for each stack, and builds the split one only when the cache can hold a block starting at 4,096.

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

**Speed (GB300):** the target's 16-token verification pass on the real NVFP4 checkpoint over a random synthetic history, as CUDA-graph replays with BF16 and NVFP4 interleaved in one run (median of 6 rounds of 10 replays). Lower is better.

| Context | Pass, BF16 → NVFP4 (ms) | Change | One full-attention layer, BF16 → NVFP4 (µs) |
| --- | --- | --- | --- |
| 4,096 (unsplit) | 5.40 → 5.52 | +2.1% | 115 → 120 |
| 32,768 (split) | 6.45 → 6.42 | −0.4% | 186 → 184 |
| 131,072 (split) | 9.61 → 9.52 | −0.9% | 430 → 424 |

**Quality:** the real NVFP4 checkpoint teacher-forced on this repository's text for 129 steps through the one-token decode kernels, comparing next-token distributions of a BF16 and an NVFP4 cache holding the same prompt. This is one document per length, not a benchmark suite.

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

Glimmer 1.5 support was developed and run on GB300 (SM103, compiled for `sm_103a`). Those GPUs report 152 SMs, so every B200-class path above ran on real hardware there: the packed and mixed targets with and without split keys, the 136-CTA grids, the fused heads and selector, the fixed-grid drafter layers, the commit kernels and the NVFP4 KV cache. The row-major layer kernel ran there too, for other widths and for batches, with its SM100 settings (six ring stages, split KV). The portable drafter kernel ran on GB300 only where a test or benchmark forced it.

Not run on real hardware:

- **SM100 (B200, GB200):** the same schedules compiled for `sm_100a`. Checked only by compiling and assembling the PTX offline.
- **GB10 (DGX Spark, SM121):** the portable target with its two-stage rings, the portable drafter, the commit kernels and the selector. Checked only by compiling and assembling the PTX offline; no timing here describes a GB10.

## Step Benchmark

```bash
uv run --locked python -m mega_decode.glimmer.bench
```

The [benchmark](../../src/mega_decode/glimmer/bench.py) loads the BF16 checkpoints on a B200-class GPU and times one batch-1 greedy step with 16-token verification (draft, verify, accept, and cache updates) as a CUDA-graph replay at each prefix: its 159-token rendered prompt, then by default 2,048, 8,192 and 16,384 tokens of it repeated. It prefills each prefix, checks the committed tokens against a host loop, and prints the median step time in ms over 8 rounds of 7 replays. `--context N` (repeatable) replaces the repeated prefixes, and `--rounds`, `--iters` and `--seed` set the timing rounds, replays per round and seed; run it on an idle, reserved GPU.

It also prints a "useful BF16 TB/s" figure: matrix bytes — including repeated uses of the vocabulary head and assistant K/V weights — divided by the step time. This is not a DRAM counter, a per-token rate, or a performance guarantee. The December 2026 B200 result of **about 83% of the nominal 8 TB/s** was for the previous BF16 release, not Glimmer 1.5.

No B200 or GB200 step time exists for Glimmer 1.5. The GB300 measurements below time parts of a step, each in isolation, and do not add up to a step time or a tokens-per-second rate.

### Drafter layer timings

All five denoising layers on a GB300 with the pinned assistants, a prefix prefilled by the real target and 16-token noise blocks: CUDA-graph replay, median over six alternating rounds of 31 replays, in µs. Each cell is the kernel / the PyTorch and Triton path it replaces.

| Assistant, histories | 63-token prefix | 2,112-token prefix |
| --- | --- | --- |
| BF16, solo | 1,069 / 1,564 | 1,130 / 1,818 |
| BF16, 4 batch slots | 1,133 / 1,611 | 1,415 / 1,867 |
| NVFP4, solo | 756 / 1,443 | 813 / 1,688 |
| NVFP4, 4 batch slots | 922 / 2,390 | 1,163 / 2,532 |

The portable kernel, forced on the same GB300 (not a measurement of a GB10 or a smaller SM100 GPU): solo BF16 1,392 / 1,566 and 1,540 / 1,817; solo NVFP4 1,423 / 1,447 and 1,517 / 1,698; four BF16 slots 2,520 / 1,738 and 3,237 / 1,870, which is why portable batches keep the PyTorch path.

### Drafter head and commit timings

GB300, synthetic inputs at the checkpoint's shapes, CUDA-graph replay medians in µs.

| Launches | 1 history | 4 batch slots |
| --- | --- | --- |
| Top-16 NVFP4 head, 15 rows per history | 121 | 208 |
| Head and greedy selector | 154 | 235 |
| Head and sampling selector | 169 | 247 |
| Commit of a 16-row block, BF16 assistant (context projection, K/V) | 118 (71, 46) | 314 (206, 107) |
| Commit of a 16-row block, NVFP4 assistant (context projection, K/V) | 121 (73, 47) | 292 (183, 114) |

Head rows are medians of five alternating rounds. Commit rows are per commit, from medians of 100 replays of eight commits; the two launches were also timed alone (in parentheses).

### Prefill timings

GB300, real pinned checkpoints and assistants, BF16 KV cache, 131,072-token cache, 2,048-token chunks: one prompt repeated or truncated to each length and prefilled from an empty cache. Median synchronized wall time of three sweeps after a warm-up at that length, including the token upload, every assistant context commit, the last logits and a greedy first token; excluding startup, tokenization and decode. These predate the warm-up change that made the NVFP4 projection kernels' row count a runtime value.

| Prompt tokens | NVFP4 (ms) | NVFP4 (tokens/s) | BF16 (ms) | BF16 (tokens/s) |
| --- | --- | --- | --- | --- |
| 512 | 90 | 5,661 | 93 | 5,497 |
| 2,048 | 291 | 7,039 | 126 | 16,316 |
| 8,192 | 1,186 | 6,906 | 523 | 15,651 |
| 32,768 | 4,981 | 6,578 | 2,323 | 14,105 |
| 131,072 | 23,578 | 5,559 | 12,927 | 10,139 |

NVFP4 prefill is slower than BF16 because its PyTorch-path projections expand the 4-bit weights to BF16 inside every K loop: the MLP projections took 183 ms of the 291 ms at 2,048 tokens.

### Warm-up timings

GB300, real pinned checkpoints, 16-token verification, greedy, `--reasoning-effort low`, BF16 KV cache, recorded HTTP requests replayed against a new server process, in seconds. Warm-up is the server's prefill and decode warm-up, excluding checkpoint loading and Warpdrive compilation. The request columns are the prompt processing time the server reports for the first request and for the resumed turn that follows it.

| Checkpoint, disk caches | Warm-up | First request, 1,974 prompt tokens | Resumed turn, 15 new tokens |
| --- | --- | --- | --- |
| NVFP4, Triton and CUDA driver caches cold | 34.80 | 0.28 | 0.09 |
| NVFP4, Triton cold, driver warm | 13.17 | 0.28 | 0.09 |
| NVFP4, both warm | 2.52 | 0.28 | 0.09 |
| BF16, both cold | 39.78 | 0.13 | 0.10 |
| BF16, Triton cold, driver warm | 5.36 | 0.14 | 0.10 |
| BF16, both warm | 3.19 | 0.14 | 0.11 |

Before this warm-up covered those shapes, the same NVFP4 requests compiled seven Triton kernels each and took 4.23 s and 3.34 s with a cold Triton cache.
