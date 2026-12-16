# mega-decode

Run a language model locally on **one GPU, one conversation at a time**. Generate a
single answer, chat in the terminal, stream responses over HTTP, or use the same
model as a coding agent with [Pi](https://pi.dev).

The goal is low latency between tokens. For a single conversation, the GPU can
spend much of each step reading model weights. mega-decode uses
[Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/0aa11a00b6d3043de92421610665f8720c5a2e04/attn_gym/warpdrive)
to fuse layer operations into fewer GPU launches. Speculative decoding lets the
model check several candidate tokens in one pass over the weights.

## Models and hardware

Use Linux (x86-64 or Arm64) on a **DGX Spark** (GB10, SM121) or an **SM100 GPU**
(such as B200 or GB200). The fused kernels use hardware features specific to
these GPUs. Even the reference backends require CUDA. All three models support
text and tool calls, not images or video. A model loads on the GPU current at
launch, so choose it with `CUDA_VISIBLE_DEVICES`; Qwen4 refuses to start if the
visible GPUs mix architectures.

| Model | `--model` | HTTP model ID | Default cache in tokens, outside Pi |
| --- | --- | --- | --- |
| [Inkling 2 Mini](#inkling-2-mini) | `inkling` (default) | `inkling-2-mini` | 131,072 |
| [Muse Glimmer 30B](#muse-glimmer-30b) | `glimmer` | `muse-glimmer-30b` | 131,072 |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | `qwen4` | `qwen4-35b-a3b` | 32,768 on Spark; 524,288 on SM100 |

These defaults are for the built-in checkpoints. Pi defaults to 131,072 tokens
for all three models. The weights, cache and workspace must fit together. Use
`--max-len` to save memory if you don't need the full context.

## Quick start

Install Git, a C compiler, a CUDA 13.2-compatible driver and [uv](https://docs.astral.sh/uv/).
The project uses Python 3.12 or 3.13. The first run downloads the weights from
Hugging Face and compiles kernels. Allow tens of GB of disk space for the weights.

```bash
git clone https://github.com/drisspg/mega-decode.git
cd mega-decode
uv sync --locked
uv run --locked mega-decode generate 'Explain speculative decoding in two sentences.'
```

`generate` streams one reply (up to 512 output tokens by default) and reports prompt
processing time and decode speed. `chat` keeps the model and conversation in memory.
It replies until it reaches a stop token or fills the cache. Both accept `--max-tokens` to
limit each reply. In `chat`, press Enter on an empty line or Ctrl-D to quit.

```bash
uv run --locked mega-decode chat
uv run --locked mega-decode --model glimmer generate 'What is the capital of France?'
uv run --locked mega-decode --model qwen4 --temperature 0 chat
```

### Choosing how to decode

Put model and sampling options **before** `generate`, `chat`, `serve` or `pi`.
Put cache and verification options **after** the command:

```bash
uv run --locked mega-decode --model qwen4 --temperature 0 serve --max-len 8192 --verify-tokens 3 --thinking
```

- `--checkpoint DIR` loads a local snapshot for the selected model.
- `--temperature 0` selects greedy decoding **without disabling speculation**.
  At positive temperatures, `--top-k` filters by logit rank, then `--top-p` keeps
  the most probable tokens until they reach the requested probability mass.
  `--top-k 0 --top-p 1` disables both filters. Inkling and Glimmer default to
  temperature 1.0 with both filters off. Qwen4 uses its checkpoint settings.
- `--backend megakernel` runs the main model (the target) alone, one token per
  step. The default `megakernel-spec` uses a smaller model (the drafter) to
  propose tokens. Only this backend accepts `--verify-tokens K`, which sets the
  block width: the current token plus **K − 1** drafts.
  The target checks them together, so a step can produce anywhere from 1 to K
  tokens. A wider block only helps if enough drafts are accepted.
- `--max-len N` sets the cache capacity for the prompt, history and reply together.
  Prompt processing (*prefill*) reuses the cache when the new prompt extends the
  cached tokens. Editing earlier turns or compacting a session can force a full prefill.

At positive temperatures, [rejection sampling](src/mega_decode/megakernel/spec.py)
uses the target's filtered probabilities for the block. Block and single-token
operations can round differently, so even greedy replies can differ between backends.

### Use Pi as a coding agent

Install Pi on your `PATH`. The npm version requires Node 22 or later. Set `PI_NODE`
to the Node executable if it isn't first on your `PATH`. Try a no-tools prompt first:

```bash
npm install -g @earendil-works/pi-coding-agent
uv run --locked mega-decode pi --no-tools 'What is the capital of France?'
```

Pi can run shell commands and change files with your permissions. Start it **from
the workspace you want it to edit**. Use a disposable workspace for experiments,
or pass `--no-tools`.

```bash
uv run --project /path/to/mega-decode --locked mega-decode pi
uv run --project /path/to/mega-decode --locked mega-decode --model qwen4 pi
uv run --project /path/to/mega-decode --locked mega-decode --model glimmer pi
```

The launcher starts its own model server on a fresh loopback port and connects Pi
with a temporary configuration. You don't need to run `serve` separately.
Interactive sessions and `serve.log` live under `$XDG_STATE_HOME/mega-decode`
(default `~/.local/state/mega-decode`). Exit Pi to release the GPU. A running
prefill may need to finish first.

### Stream over HTTP

```bash
uv run --locked mega-decode serve
```

From a second terminal:

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

The server handles one request at a time and always streams server-sent events
(SSE). It has **no authentication**; keep it on loopback. Send the conversation
history in `messages` on each turn.
To switch models, restart with `--model` before `serve` and use the matching HTTP
model ID above. Sampling is fixed at startup: the server ignores `temperature`,
`top_k` and `top_p` in requests, including those from Pi. Requests can override
`reasoning_effort`.

## Inkling 2 Mini

By default, [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
loads the [Pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/tree/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c)
even outside Pi. Pass `--adapter ''` for the base model or `--adapter DIR_OR_HUB_REPO`
to merge a different attention LoRA.

```bash
uv run --locked mega-decode --reasoning-effort low generate 'What is 7 × 8?' --show-thinking
uv run --locked mega-decode --backend megakernel --loops 2 chat --max-len 4096
uv run --locked mega-decode --temperature 0 --no-parallel-prefill serve --verify-tokens 2 --max-len 8192
```

- `--reasoning-effort` accepts `none`, `minimal`, `low`, `medium`, `high` (default),
  `xhigh`, `max` or a number from 0 to 0.99. `--show-thinking` displays reasoning in
  the terminal without changing generation or history. HTTP and Pi receive it separately.
- The [DSpark drafter](src/mega_decode/inkling/draft.py) and [target](src/mega_decode/inkling/megakernel.py)
  support widths 2, 4 (default) and 8. Width 8 exceeds Spark's shared memory. Set
  `--max-len` to a multiple of 64 for the megakernels.
- Speculative decoding uses [parallel prefill](src/mega_decode/inkling/prefill.py)
  for 512 or more new tokens. `--no-parallel-prefill` uses verification blocks
  throughout. The two paths can round differently.
- Local checkpoints default to no adapter and, outside Pi, a 40,960-token cache.
  Packed weights (`hf_quant_config.json`) use the megakernel, speculating when
  `mtp.safetensors` is present. Unpacked weights use the PyTorch reference backend.
  For Varloop, `--loops N` sets a positive number of core passes. Use target-only
  decoding because DSpark expects features from fixed passes.

## Muse Glimmer 30B

The BF16 [target](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)
is a 59.6 GB download. The loader skips the vision tensors in the checkpoint.
Speculative decoding also loads the 5.1 GB [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/tree/c676cce91658f9568aaf264a416211e2782735b7).
With `--checkpoint DIR`, a local `DIR/assistant/` takes precedence over the Hub assistant.
Use `--backend megakernel` to run without it.

```bash
uv run --locked mega-decode --model glimmer pi
uv run --locked mega-decode --model glimmer serve
```

`--reasoning-effort` accepts `low`, `medium`, `high` (default) or `xhigh`.
Glimmer has no reasoning-off mode. The maximum cache is 131,072 tokens.
The default verification width is 16. Use `--verify-tokens` to choose a width
from 2 to 16. A smaller width reduces the target's work, but
[DFlash](src/mega_decode/glimmer/dflash.py) still processes all 16 positions.

**Mixed verification on Blackwell.** Load the [NVIDIA mixed checkpoint](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4/tree/47818374517751c48c55cde2621594926b1888b6)
with `ref.load_weights(checkpoint, device=device, mixed=True)` in Python. The target and
BF16 assistant share the packed vocabulary head. Prefill uses separate projections
and FlashAttention. During decode, the [portable layer](src/mega_decode/glimmer/layer.py)
reads packed weights directly. For 16-token verification on a 148-SM B200 it uses
[the same target schedule](src/mega_decode/glimmer/target_sm100.py) as packed BF16.
[Two groups of warps](src/mega_decode/glimmer/target_sm100_quant.py) expand NVFP4
weights directly into tensor memory for BF16 tensor cores. When gate and up are
both NVFP4, they share one matrix multiply. Down can consume the completed
prefix of activations while the remaining gate/up tiles finish. FP8 projections
use the checkpoint's activation scales and native FP8 tensor cores. Attention,
normalization and the MLP stay in the same launch: 52 target kernels for 52 layers.
The portable and B200 reductions can round differently. The CLI still loads BF16.

Custom recipes must use matching gate/up formats. Within each shared input group
(Q/K/V/attention gate or MLP gate/up), either all projections use FP8 with the same
input scale or none use FP8. Otherwise the fused runner raises
`layer_quant.UnsupportedRecipe`; use `ref.ReferenceTarget` for unfused verification.

**BF16 decode versus prefill.** Glimmer processes prompts in chunks with FlashAttention.
During decode, each [target](src/mega_decode/glimmer/target_sm100.py) and
[assistant](src/mega_decode/glimmer/draft_sm100.py) layer runs in a single GPU
launch, overlapping weight reads with computation. For 16-token verification
on a 148-SM B200, the loader [packs the target weights](src/mega_decode/glimmer/packing.py)
in the order the decoder reads them. The decode kernel loads those tiles directly.
Prefill uses PyTorch's dense linear layers, so each prompt chunk needs an extra
read and write to unpack each matrix. Unpacking one at a time avoids keeping
another 50 GB of weights on the GPU.
Other target widths and GPUs use the [row-major kernel](src/mega_decode/glimmer/layer.py).
Both use BF16 weights, but the order of additions can change the logits and replies.

In a December 2026 run on a B200, useful BF16 matrix bandwidth reached **about 83% of
the nominal 8 TB/s** for a batch-one greedy step with a 63-token prefix and 16-token
verification. The [benchmark](src/mega_decode/glimmer/bench.py) counts matrix bytes,
including repeated uses of the vocabulary head and assistant K/V weights, and divides
by the time for one full step (draft, verify, accept and update caches). This is not
a DRAM counter, a per-token rate or a performance guarantee. To measure it on an idle
148-SM B200:

```bash
uv run --locked python -m mega_decode.glimmer.bench
```

## Qwen4-35B-A3B

The default [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)
is a 60 GB download. For the [BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)
(about 106 GB), use `--precision bf16` on SM100. Omit `--precision` when loading a
local snapshot with `--checkpoint`.

```bash
uv run --locked mega-decode --model qwen4 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 --precision bf16 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 --backend megakernel generate 'Explain a CUDA graph.'
uv run --locked mega-decode --model qwen4 pi --no-tools 'What is the capital of France?'
uv run --locked mega-decode --model qwen4 serve
```

- Both Hub checkpoints sample at temperature 1.0, top-k 20 and top-p 0.95. Local
  checkpoints use `generation_config.json` and default to greedy if the file is
  missing or sampling is off. Sampling can help with [repetitive greedy replies](examples/reproduce_qwen4_greedy_loop.py).
- Enable reasoning with `--thinking` after the command. Pi starts at `high`;
  use `pi --no-thinking` to turn it off.
- The checkpoint's [multi-token predictor](src/mega_decode/qwen4/mtp_kernel.py)
  supports verification widths 2, 3 (default) and 4. Cache capacity must be a
  multiple of 4 because the attention index groups tokens in fours. On Spark,
  `--backend spark` selects single-token PyTorch decode instead of Warpdrive.

**Why prompt length can affect results.** For short turns the [chat driver](src/mega_decode/qwen4/chat.py)
can replay known tokens through the decode kernels without drafting or sampling.
Longer prompts, or blocks that can't be padded within the cache, use
[batched prefill](src/mega_decode/qwen4/prefill.py). With FP8 weights, batched
prefill and Spark decode use BF16 activations for the routed experts. SM100 decode
quantizes those inputs to FP8 as well. The two prefill paths can therefore produce
different logits, even with the same checkpoint.

<details>
<summary>Optional Qwen4 draft vocabulary</summary>

The drafter scores the full vocabulary by default. A [shortlist for English and code](examples/draft_vocab/ids_comb-96.json)
reduces that work but may hurt acceptance on other text. Only the drafter is
restricted; the target still scores the full vocabulary before filtering.

```bash
uv run --locked mega-decode --model qwen4 --draft-vocab examples/draft_vocab/ids_comb-96.json generate 'Write a Python binary search.'
```

To [build your own list](examples/draft_vocab/choose_vocab.py) on CPU, count Qwen4
token IDs separately for target completions (without prompts) and an independent
corpus. Save each histogram as `{"token_ids":[10,42],"counts":[3,1]}`.

```bash
uv run --locked python examples/draft_vocab/choose_vocab.py --target completions.json --corpus corpus.json --size 98304 my-ids.json
```

</details>

## Development

The [runtime](src/mega_decode/runtime.py) selects a model-specific decoder
([Inkling](src/mega_decode/inkling), [Glimmer](src/mega_decode/glimmer) or
[Qwen4](src/mega_decode/qwen4)). The [shared decoder](src/mega_decode/megakernel)
handles sampling, CUDA graph replay and [streaming](src/mega_decode/megakernel/serve.py).
The [pinned Attention Gym dependency](pyproject.toml) provides Warpdrive and the attention kernels.
See Warpdrive's [warp roles](https://github.com/meta-pytorch/attention-gym/blob/0aa11a00b6d3043de92421610665f8720c5a2e04/docs/warpdrive/roles.md)
and [compile cache](https://github.com/meta-pytorch/attention-gym/blob/0aa11a00b6d3043de92421610665f8720c5a2e04/docs/warpdrive/cache.md)
for how the kernels overlap loads with computation and reuse compiled code.

There is no hosted CI. Run the checks locally from the repository root:

```bash
uv run --locked python -m tools.verify host    # lockfile, ruff and every CPU test, GPUs hidden
uv run --locked python -m tools.verify device --transformers-src DIR  # every test on one reserved SM100 GPU; only tests for other hardware may skip
```

[AGENTS.md](AGENTS.md) lists the commands.

Fused Qwen4 tests run on SM100 or GB10; some staged tests require SM100.
The Qwen4 Hugging Face comparisons need the `src` directory of Transformers at revision
`cff9901b` (`--transformers-src` for `tools.verify host` or `device`), and the tokenizer
tests need each family's tokenizer and chat template in the Hugging Face cache; the CLI
tests need neither, nor real weights. For a real-checkpoint smoke test, run
`tools.verify real` (Inkling, Qwen4) or the no-tools Pi commands above (Glimmer).

<details>
<summary>Checkpoints, benchmarks and replay checks</summary>

On GB200, replay the [Inkling fixtures](examples/inkling_decode_gb200.json) with
the [unadapted checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
to check logits, cache contents and greedy replies:

```bash
uv run --locked python examples/replay_inkling_decode.py /path/to/Inkling-2-Mini
```

The Qwen4 developer CLI exposes additional backends and a `--revision` option.
Omit `--prompt` for interactive use. To measure one fixed-position decode step
on SM100 rather than a full reply, use the benchmark module:

```bash
uv run --locked python -m mega_decode.qwen4.chat --help
uv run --locked python -m mega_decode.qwen4.bench --schedule megakernel --json-out qwen4.json
```

For the [Qwen4 examples](examples), replace `/path/to/snapshot` with the local BF16
checkpoint directory. The [long-prompt](examples/bench_qwen4_prefill.py) and
[short-turn](examples/bench_qwen4_resume.py) benchmarks use the same corpus and
allocate a 524,288-token cache. Pass `--backend megakernel` to the short-turn
benchmark for single-token replay.

```bash
curl -fL 'https://raw.githubusercontent.com/GITenberg/Moby-Dick--Or-the-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt' -o 2701-0.txt
uv run --locked python examples/bench_qwen4_prefill.py /path/to/snapshot 2701-0.txt qwen4-prefill.json --validate
uv run --locked python examples/bench_qwen4_resume.py /path/to/snapshot 2701-0.txt qwen4-resume.json --backend megakernel-spec
```

Check [greedy trajectories](examples/qwen4_trajectories.json), time [decode](examples/bench_qwen4_decode.py)
and [sampling](examples/bench_qwen4_sampling.py), or [check the sampler](examples/check_qwen4_sampling.py):

```bash
uv run --locked python examples/bench_qwen4_decode.py /path/to/snapshot --json-out qwen4-decode.json
uv run --locked python examples/bench_qwen4_sampling.py /path/to/snapshot --json-out qwen4-sampling.json
uv run --locked python examples/check_qwen4_sampling.py confirm /path/to/snapshot --json-out confirmation.json
uv run --locked python examples/check_qwen4_sampling.py replay /path/to/snapshot --json-out replay.json
uv run --locked python examples/check_qwen4_sampling.py seeds /path/to/snapshot --json-out seed-cohorts.json
```

</details>

### Inside a Glimmer layer

Compare the row-major and packed target schedules on a 148-SM B200. The
[capture example](examples/trace_glimmer_layer.py) uses the same synthetic BF16
inputs for both schedules: one sliding layer, 16 tokens and 63 cached positions.
No checkpoint is needed. Run the [inspector](examples/inspect_glimmer_layer.py)
from the checkout on an idle GPU. Pick a new directory for each capture:

```bash
timeout -k 5s 20m uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --capture
```

Open **`glimmer-traces/packed/waits.html`** locally. Drag across time to zoom,
use W/S to zoom and A/D to pan, or double-click to reset. Click a CTA (thread
block) to see the other warps. Tiles and waits take the color of the phase
they belong to, even when a loader is working ahead of compute. Gray means
there is no matching phase. Add another CTA to compare on the same time axis.
Try CTAs 37, 80 and 104 in both `row/` and `packed/`.

**Measured** shows warp 1 timestamps. **Predicted** uses a
[model of this probe](examples/glimmer_schedule.py) calibrated on earlier B200
captures, not the file you open. It estimates when inputs become available
and how long each wave of BF16 tiles takes. It does not simulate individual
loads or predict uninstrumented latency. **Both** puts the prediction above
the measurement. Hover for **Typical**, the median duration in this capture
for CTAs with the same modeled assignment across the layer, including
which projections they own and which handoffs issue prefetches.

- **`roles.html`** shows the lighter capture without channel wait markers.
  Use this view first. Adding wait markers can move time from gaps into
  `grid.sync` and change the durations of the projections themselves.
- **`pipeline.html`** shows the kernel's static warp roles and communication
  channels. Select a role or channel to inspect its connections.
- **`phases.pftrace`** aligns the two launches at the first phase on warp 1.
  Its counters include every CTA in a phase, even those skipping a tile.
  Look at `mlp.down`: the row-major grid divides 208 tiles among 136 CTAs, so
  72 CTAs do twice the work. The packed kernel assigns one wider tile to each
  of 104 CTAs. Of the 148 packed CTAs, 104–147 take gate/up work instead of
  Down. CTA 80 skips gate/up and enters Down early, so its Down marker
  includes time waiting for activations.
- **`{row,packed}/roles.pftrace`** shows nested phases and tiles. Row-major uses
  one weight loader and eight compute warps. Packed separates weight loads,
  activation loads and tensor-core issue. Warp 11 warms the instruction
  stream on selected CTAs. Pairs of CTAs share activations and
  reuse each load across three gate/up pairs. Selective handoffs replace the
  full-grid barriers; a handoff can include prefetch work.
- **`{row,packed}/waits.pftrace`** uses Attention Gym's Warpdrive postprocessor
  for faded waits, channel counters and inferred blocking arrows where available.
  Warp 0 is omitted from the measured views because divergent polling can
  split its IKET records. Gaps need not be idle time.

Rebuild views without a GPU by omitting `--capture`. Select detailed Perfetto
tracks with repeated `--cta` flags and adjust the minimum displayed wait in
nanoseconds (default 128). CTAs 136–147 only exist in the packed grid. If
none of the selected CTAs belong to a grid, its detail files are omitted.
The HTML views keep all CTAs selectable:

```bash
uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --cta 71 --cta 72 --min-wait-ns 256
```

Reserve the GPU before capture (for example, prefix the command with `gpu-run --timeout 30 auto --`
if installed). Use the unmarked graph timings (input restore plus layer) for
speed. They alternate which schedule goes first in each round. Each IKET
capture checks its output, cache and scratch against its own unmarked run.
Waits overlap across warps and instrumentation changes timing; don't add them
as savings.

### Reusing decoder primitives

<details>
<summary>Shared CuTeDSL operations and examples</summary>

Choose the smallest device operation that matches the checkpoint. These CuTeDSL helpers
run inside the caller's kernel, not as separate launches.

| Operation | Shared primitive | Example |
| --- | --- | --- |
| Dense BF16 projection | [`multi_gemv.dense_tile`](src/mega_decode/megakernel/multi_gemv.py) consumes [`ring.load_boxes`](src/mega_decode/megakernel/ring.py) stages, with optional paired gate/up weights | [Portable Glimmer target and DFlash](src/mega_decode/glimmer/layer.py) |
| Uncapped BF16 SwiGLU | [`regmath.swiglu`](src/mega_decode/megakernel/regmath.py) rounds both inputs, SiLU and the product separately | [Qwen4 experts](src/mega_decode/qwen4/moe_kernel.py) and Glimmer |
| BF16 dot products with custom layouts | [`multi_gemv.mma_unit`](src/mega_decode/megakernel/multi_gemv.py) takes two rows of packed A words and one of B | [Inkling draft QK](src/mega_decode/inkling/draft_backbone_kernel.py) and [Qwen4 indexed attention](src/mega_decode/qwen4/indexed_half.py) |
| Split attention | [`attention.split_scales`](src/mega_decode/megakernel/attention.py) merges log2 softmax statistics | [Inkling draft attention](src/mega_decode/inkling/draft_backbone_kernel.py) |

Keep the schedule, masking, cache updates and model-specific math in the family. For example,
Inkling softcaps its gate and up projections, so it cannot substitute the uncapped SwiGLU.
See the [shared package notes](src/mega_decode/megakernel/AGENTS.md) for launch epochs, cache
keys and the speculative driver.

</details>

## License

The Pi model template and token-rate extension are adapted from Attention Gym's
`attn_gym/warpdrive/examples/inkling_megakernel/pi` at [f08d50c0](https://github.com/meta-pytorch/attention-gym/commit/f08d50c05b97aec0e47678ba146f576cbe7d06a4) under the
[BSD 3-Clause license](LICENSE).
