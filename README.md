# mega-decode

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), or
[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) locally with
[Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/f08d50c05b97aec0e47678ba146f576cbe7d06a4/attn_gym/warpdrive).
Use any model from a terminal, a streaming HTTP client, or [Pi](https://pi.dev).

mega-decode owns [Inkling](src/mega_decode/inkling), [Qwen4](src/mega_decode/qwen4),
[Glimmer](src/mega_decode/glimmer), and their [shared decoder](src/mega_decode/megakernel). Attention Gym is pinned to
`f08d50c0` on `main` for Warpdrive and its attention kernels.

This is a single-user example for one GPU. The model runs in the same Python process as
the HTTP server. Pi is the client, so you can try the same decoder with or without an agent.

## Quick start (Inkling)

Inkling is the default, tested on a DGX Spark (GB10) running Linux. For Qwen4 on Spark or GB200,
see [Qwen4](#qwen4-35b-a3b) below. Use a CUDA 13.2-compatible driver,
Git, a C compiler and [uv](https://docs.astral.sh/uv/). The first run downloads the
checkpoint and [Pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)
from Hugging Face and compiles kernels. Allow space for tens of GB of weights.

```bash
git clone https://github.com/drisspg/mega-decode.git
cd mega-decode
uv sync --locked
uv run --locked mega-decode generate 'Explain speculative decoding in two sentences.'
```

### Chat in the terminal

`mega-decode chat` keeps the model and conversation in memory between turns; no Pi or
HTTP client is needed. Press Enter on an empty line or Ctrl-D to quit. `generate` answers
one prompt (up to 512 output tokens by default); `chat` decodes until a stop token or full
cache by default. Both accept `--max-tokens` to cap each reply.

```bash
uv run --locked mega-decode chat
uv run --locked mega-decode --reasoning-effort low generate 'What is 7 × 8?' --show-thinking
uv run --locked mega-decode --backend megakernel --loops 2 chat --max-len 4096
```

Inkling reasoning is hidden in the terminal by default. `--show-thinking` displays it
between `[thinking]` and `[/thinking]`; it does not change generation or remove reasoning
from the conversation history. HTTP and Pi receive reasoning separately from answer text.

### Use it as a coding agent

Install Pi on your PATH (tested with Pi 1.10.0 and Node 22.19.0). For npm Pi, set `PI_NODE`
if the Node 22+ binary isn't first on your PATH. Try a no-tools prompt first:

```bash
npm install -g @earendil-works/pi-coding-agent
uv run --locked mega-decode pi --no-tools 'What is the capital of France?'
```

Pi starts the model server and client together. All three models default to
131,072 context tokens in Pi. Override this with `pi --max-len N`.
Run the interactive command **from the workspace you want Pi to edit**:

```bash
uv run --project /path/to/mega-decode --locked mega-decode pi
uv run --project /path/to/mega-decode --locked mega-decode --model qwen4 pi
uv run --project /path/to/mega-decode --locked mega-decode --model glimmer pi
```

Pi can run shell commands and change files with your permissions. Use a disposable
workspace for experiments, or pass `--no-tools`. The launcher binds a fresh loopback port
and uses a temporary Pi configuration. It doesn't attach to an existing server or install
a service. Interactive sessions and `serve.log` live under `$XDG_STATE_HOME/mega-decode`
(default `~/.local/state/mega-decode`). Exit Pi to release the GPU. A running prefill may
still need to finish first.

### Use the streaming endpoint

```bash
uv run --locked mega-decode serve
```

From a second terminal:

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

This endpoint serves one conversation at a time and always streams SSE. It has no
authentication. Don't expose it to the network. All three models fix sampling at startup:
put `--temperature`, `--top-k` and `--top-p` **before** `generate`, `chat`, `serve` or
`pi`. HTTP request fields `temperature`, `top_k` and `top_p` are ignored, including
requests from Pi. Use `mega-decode --temperature 0 serve` for greedy decoding. Requests
can override the launch-time reasoning effort with `reasoning_effort`.

## How Inkling uses Warpdrive

[The runtime](src/mega_decode/runtime.py) configures the [Inkling backend](src/mega_decode/inkling)
for the shell, HTTP and Pi.

1. **Prefill.** Reuse the cached prompt prefix. Fewer than 512 new tokens take the
   verify path; larger suffixes use [parallel PyTorch prefill](src/mega_decode/inkling/prefill.py)
   in chunks of at most 2,048 tokens, with FlexAttention and batched expert projections.
   Editing old messages or compacting a session can require a full prefill.
2. **Draft and verify.** The [DSpark drafter](src/mega_decode/inkling/draft.py)
   proposes three tokens. The [Inkling megakernel](src/mega_decode/inkling/megakernel.py)
   verifies the current token and all three proposals together. The default is temperature
   1.0 with [rejection sampling](src/mega_decode/megakernel/spec.py), inside a CUDA graph.
   Inkling does not filter by default. Set `--top-k` or `--top-p` to filter both the draft
   and target distributions.
3. **Stream.** The [single-conversation server](src/mega_decode/inkling/serve.py) emits text,
   tool calls and token counts. If the client disconnects, it restores the prompt's convolution
   rings so a retry can reuse the prefill. Pi shows decode speed in the footer.

**Which Inkling numerics?** The model uses the optimized kernels from
Attention Gym `0cac2080` (an unmerged branch, since deleted; this repository is now its home),
with the sampled verifier and parallel prefill from `11ab2818` (likewise). On supported GPUs,
compatible multi-token expert projections apply their scales inside native block-scaled
MMA instead of first dequantizing to BF16. The LM head also keeps the checkpoint's
FP32 projection before softcapping instead of rounding it to BF16. Both changes can
alter logits and continuations compared with `11ab2818`, including greedy output.

The [GB200 fixtures](examples/inkling_decode_gb200.json) check both layers of behavior:
full FP32 logits, all 49 visit states and cache bytes for six forwards (including changed-input
CUDA graph replay), and eight 256-token greedy replies at each of verify widths 4 and 8,
including each step's commit count. To replay them on a GB200 with the unadapted
[checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9):

```bash
uv run --locked python examples/replay_inkling_decode.py /path/to/Inkling-2-Mini
```

**Decode speed on GB200.** On those eight fixed prompts, three old/new process pairs
(AB, BA, AB) ran on one GPU. Each process warmed all eight replies, restarted each chat,
and timed only the captured decode loop and readback. Times below are median milliseconds
per committed token, including the final replay's overrun but excluding the prefill seed.
At width 8, faster steps outweighed the additional steps needed on these continuations.

| Verify width | `11ab2818` ms/commit | Local ms/commit | Old/local speedup | Accepted drafts / verify steps (old → local) |
|---:|---:|---:|---:|---:|
| 4 | 2.147 | 1.410 | 1.52× | 1,219 / 848 → 1,197 / 856 |
| 8 | 2.306 | 1.875 | 1.23× | 1,425 / 644 → 1,108 / 944 |

To isolate numerical differences from diverging continuations, we fed both targets the
same `11ab2818` greedy tokens at their original verify positions. Across the full 256
positions per prompt, top-1 agreed on **2,014/2,048 (98.34%)** at width 4 and
**1,970/2,048 (96.19%)** at width 8. Mean full-vocabulary KL(old ∥ local) was 0.0122 and
0.0195 nats. On disagreements, the old top-1 minus runner-up margin was 0.174 and 0.160
logits at the median, respectively. All nine disagreements with old margins above 2 logits
came *after* the old response's first stop: through that stop, agreement was 1,204/1,224
and 1,180/1,214. This measures agreement on fixed inputs, not answer accuracy.

**Inkling launch options** (before `generate`, `chat`, `serve` or `pi`):

- `--backend megakernel` selects the target alone (one token per step). `megakernel-spec`
  uses DSpark. `--loops N` overrides the checkpoint's number of core passes; `N` must be
  positive and DSpark's fixed feature visits do not support an override. Use target-only
  decode for Varloop, e.g. `--checkpoint DIR --backend megakernel --loops 2` for packed weights.
- `--parallel-prefill` (default for `megakernel-spec`) uses parallel PyTorch prefill for
  suffixes of **512 or more** tokens, ending with one verify block. `--no-parallel-prefill`
  uses verify blocks throughout. These modes can round differently.
- `--adapter DIR_OR_HUB_REPO` merges an attention LoRA into the weights. `--adapter ''`
  disables the built-in Pi adapter. `--reasoning-effort` sets the template's effort:
  `none`, `minimal`, `low`, `medium`, `high` (default), `xhigh`, `max`, or a number
  from `0` to `0.99`. Pi starts at the requested effort.

**After the command**, use `--max-len N` to set the token cache capacity (a multiple of
64 for Inkling megakernels). `--verify-tokens K` sets the speculative block width,
including the anchor: **2, 4 (default), or 8**. Use 2 or 4 on DGX Spark. Width 1 uses
`--backend megakernel`, not `--verify-tokens`. For example:

```bash
uv run --locked mega-decode --temperature 0 --no-parallel-prefill serve --verify-tokens 2 --max-len 8192
```

The built-in profile uses 131,072 context tokens. For a local merged Inkling checkpoint,
`mega-decode --checkpoint DIR pi` defaults to no extra adapter. Outside Pi,
local Inkling checkpoints default to 40,960 tokens.
Packed weights use the megakernel, speculating when `mtp.safetensors` is present.
Unpacked weights automatically use the PyTorch reference backend. All profiles require CUDA.

## Muse Glimmer 30B

Use the BF16 text decoder on a single DGX Spark (SM121) or SM100 GPU. The first
speculative run downloads Meta's [target](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)
(59.6 GB) and [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/tree/c676cce91658f9568aaf264a416211e2782735b7)
(5.1 GB). The target shards include vision weights, but the loader skips those tensors.

```bash
uv run --locked mega-decode --model glimmer generate 'What is the capital of France?'
uv run --locked mega-decode --model glimmer pi
uv run --locked mega-decode --model glimmer serve
```

The default is a 131,072-token cache, high reasoning effort, temperature 1.0 and a
16-token verify block. Set `--reasoning-effort` to low, medium, high or xhigh before
the command. Use `--temperature 0` for greedy verification or `--backend megakernel`
for single-token decode without the assistant. Pass `--verify-tokens 2` through
`--verify-tokens 16` after the command to verify a shorter prefix or the full block.
The assistant always denoises all 16 positions. With `--checkpoint DIR`, a local
`DIR/assistant/` takes precedence over the pinned Hub assistant. The HTTP model ID
is `muse-glimmer-30b`. Text and tool calls are supported; images and video are not.

Prefill uses chunked FlashAttention. Decode uses one cooperative [Warpdrive
launch](src/mega_decode/glimmer/layer.py) per target layer and per [DFlash
noise layer](src/mega_decode/glimmer/dflash.py). Each layer keeps projections,
attention, norms, residuals and the MLP in the same kernel. Embedding, vocabulary
heads, acceptance and the assistant's context update run outside those layer
kernels in the same CUDA graph. Each verification block commits context in two
launches: tap projection with RMSNorm, then all five layers’ K/V projections with
key normalization, RoPE and cache writes. Positive temperatures use rejection
sampling against the target distribution. As with Inkling, filters default to off;
`--top-k` and `--top-p` apply to both the drafter and the target.

**Layer tuning.** For greedy 16-token verification at a fixed 2,048-token prefix,
balancing the Q/K/V and gate tiles across CTAs, increasing the TMA ring from two
to six stages and unrolling the K loop four ways reduced a full step on one B200
from 27.44 to 21.41 ms.

On SM100 the target splits each KV scan across eight compute warps and merges
their softmax results in shared memory, without another launch. On a 148-SM B200,
136 CTAs each process two Q/K/V or gate tiles. Together these changes reduced
the same 2,048-token benchmark from 21.39 to 14.96 ms in a separate run, and a
16,384-token prefix from 34.12 to 16.69 ms. Splitting changes the reduction order,
so logits need not match bit for bit. The assistant retains the warp-local scan.

To compare against `f4121a3`, repeat the rendered “Write a prime sieve in Python.”
prompt to the requested length and prefill once. Replay a greedy verification graph
that restores the same anchor and position before each step. Alternate the two
builds over six rounds and take the median of the four-replay medians.

Spark keeps warp-local attention, two stages and no K unroll: in isolation,
its down projection streamed 234 GB/s of BF16 weights at two stages versus
228 GB/s at five. These are effective weight rates, not DRAM counter readings.

## Qwen4-35B-A3B

On **DGX Spark (GB10)** the CLI selects the `megakernel-spec` backend
with a 32,768-token context outside Pi and the [official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)
(60 GB download). Routed experts and the n-gram embedding table stay in FP8 storage.
The fused Warpdrive kernels read FP8 weights directly and apply scales for BF16
computation. Activations stay in BF16 instead of using the checkpoint's dynamic FP8
quantization, so logits can differ from native FP8 inference. The MTP drafter expands
its single expert layer to BF16 once at load. Batched prefill uses a packed Gated
DeltaNet recurrence and paged sparse attention beyond the dense window.
Use `--backend megakernel` for single-token Warpdrive decode or
`--backend spark` for the slower PyTorch comparison.

On **SM100** the CLI also selects the official FP8 checkpoint by default, with a
524,288-token context. Use the same `uv sync --locked` setup as above; the first run downloads
the checkpoint and compiles the kernels. For the
[pinned BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)
(about 106 GB; leave GPU memory for the caches and workspace as well), put `--precision bf16`
before `generate`, `chat`, `serve` or `pi`. `--checkpoint DIR` selects a local snapshot instead:

```bash
uv run --locked mega-decode --model qwen4 --precision bf16 generate 'Explain speculative decoding in two sentences.'
```

**GB200 decode uses W8A8 for the routed experts.** The plain decoder, speculative verifier
and MTP drafter read packed E4M3 weights with one FP32 scale per 128 × 128 block. Both
expert inputs (gate/up and down) are rounded to E4M3 per token and 128 columns. The dot
products use those quantized values with FP32 accumulation and scaling. The single-token
kernel widens codes exactly to BF16 for CUDA-core FMAs. The verifier issues E4M3-operand
warp MMA in PTX; on SM100 the assembler widens to FP16 tensor-core MMA. Neither path uses
native FP8 `tcgen05`. The router, shared expert, attention and output head remain BF16;
the n-gram embedding scales only the rows it gathers. The MTP expert layer stays packed.

**Batched prefill is weight-only (W8A16) on both architectures.** It reconstructs each
expert projection for a BF16 grouped matmul without a second resident copy of the model.
On GB200 a short prompt or resumed suffix can instead replay the decode graph; this uses
W8A8. The two prefill paths can therefore return different logits by design.

On one GB200, greedy decoding over four fixed prompts took **2.154 ms per committed token
plain and 1.397 ms speculative**, versus **2.175 and 1.667 ms** with the BF16 checkpoint.
The plain difference is small; the speculative gain includes both faster steps and more
accepted tokens. With a 524,288-token cache, W8A16 batched prefill processed 22.2k / 63.5k /
62.4k input tokens/s at 2K / 8K / 32K, versus 20.9k / 71.8k / 68.1k for BF16. The 2K
ordering varied across runs. At 32K, peak allocated GPU memory fell from **120.78 to 71.53 GiB**.

On 521 teacher-forced predictions (390 distinct contexts), plain / three-token verification
matched native HF FP8's top token on **503 / 500** rows (mean KL from HF: 0.0291 / 0.0285
nats), and their respective BF16 backends on **504 / 495**. Even with the same BF16 weights,
plain and verify agree on only 375 of the 390 distinct contexts. These figures check for
regressions, not general model quality or bitwise parity. The [FP8 measurements](examples/qwen4_fp8_gb200.json)
include raw timing rounds, per-continuation scores and seed margins.

Other examples using the default checkpoint:

```bash
uv run --locked mega-decode --model qwen4 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 --temperature 0 chat  # greedy, still speculative
uv run --locked mega-decode --model qwen4 pi --no-tools 'What is the capital of France?'
uv run --locked mega-decode --model qwen4 serve
```

**Qwen4 samples by default**, using the selected checkpoint's `generation_config.json`.
Both pinned checkpoints (FP8 and BF16) enable sampling at temperature
**1.0**, **top-k 20**, **top-p 0.95**. `--temperature 0`
selects greedy decoding on either backend. With a positive temperature, top-k keeps tokens at
or above the kth logit; top-p then keeps the smallest highest-probability prefix reaching the
requested mass, taking the lowest token IDs first if the cutoff splits a tie. Override either
filter independently; `--top-k 0 --top-p 1` disables both.
If the checkpoint has no generation config or does not enable `do_sample`, the default is greedy.
When `do_sample` is enabled, omitted or null fields take the Transformers defaults of temperature
1.0, top-k 50 and top-p 1.0. The launcher prints the resolved policy. When checkpoint
defaults are needed, an unreadable or malformed config is an error rather than a silent
switch to greedy. Sampling can break a greedy repetition loop; it does not
prevent every loop. For example, asked for prime-number programs in Python, C, Haskell,
Brainfuck and Malbolge, the greedy verifier produced 102 consecutive `8` tokens (ID 23).
Teacher-forcing the same generated prefix into the independent eager PyTorch target put
ID 23 first at all 16 positions checked: the margin over the runner-up was 3.125–4.625
logits (median 4.0625). This reproduced a model preference, not a verifier disagreement.
See the [recorded tokens and margins](examples/qwen4_greedy_loop.json) and the
[reproduction command](examples/reproduce_qwen4_greedy_loop.py).

Qwen4 uses the base checkpoint without an adapter. Outside Pi, SM100 defaults to
a **524,288-token context**. On
`generate`, `chat`, `serve` and `pi`, use `--max-len` for a smaller cache, `--verify-tokens`
for the speculative block width (2, 3 or 4 tokens, including the anchor), and `--thinking`
to enable reasoning. For example: `mega-decode --model qwen4 serve --max-len 8192 --verify-tokens 3 --thinking`.
Pi starts at `high` reasoning effort. Use `pi --no-thinking` to disable reasoning.
The streaming endpoint at `127.0.0.1:8765` accepts
the same chat request as Inkling (use `"model":"qwen4-35b-a3b"`), including tool calls
and `reasoning_effort`. It caches one text conversation at a time. Longer prompts are token-batched within a
request; independent requests are not. Images and video aren't supported.
As with Inkling, start interactive Pi in the workspace you want it to use.

**How it decodes.** The [Qwen4 plain decoder](src/mega_decode/qwen4/runner.py) splits
each layer into two cooperative launches: Gated DeltaNet or indexed attention, then a
mixture-of-experts MLP. The launches use Warpdrive [warp roles](https://github.com/meta-pytorch/attention-gym/blob/f08d50c05b97aec0e47678ba146f576cbe7d06a4/docs/warpdrive/roles.md)
to overlap tile loads and compute, and [tagged words](src/mega_decode/megakernel/tagged.py)
to pass intermediate values between thread blocks. Warpdrive's [compile cache](https://github.com/meta-pytorch/attention-gym/blob/f08d50c05b97aec0e47678ba146f576cbe7d06a4/docs/warpdrive/cache.md)
keys the compiled kernels on source, target and toolchain.

For short uncached prompts and suffixes, the production megakernel backends (`megakernel`
and `megakernel-spec`) replay the known tokens through a captured fixed-width CUDA graph
(`StepPrefill` in [the chat driver](src/mega_decode/qwen4/chat.py)) without proposing drafts
or sampling (`megakernel-spec` commits the target features to MTP), provided the suffix is
below the replay threshold (**96** tokens for `megakernel-spec`; for `megakernel`,
**32** on GB10 or **48** on SM100)
and any block padding fits in the cache (padded rows are causal and overwritten before use,
like rejected drafts). Longer suffixes, suffixes too close to the cache end to pad, and all
developer backends (`reference`, `torch`, `spec-torch`, `spark`, `staged`, `visit`) use
[token-batched prefill](src/mega_decode/qwen4/prefill.py) in chunks of up to 8,192 tokens
on GB10 or 16,384 on SM100. GB10 chunks of 32 tokens or more use FlexGEMM with
PyTorch's bundled QuACK backend for both grouped expert projections. For FP8 checkpoints
these are grouped **BF16** matmuls after block scaling, not native block-scaled FP8 matmuls.

In token-batched prefill, dense projections use BF16 matrix multiplies; routed tokens are
sorted by expert for two grouped GEMMs, and each token's eight routed contributions are
rounded and added sequentially in ascending expert order in BF16 before adding the shared
expert (`fast.grouped_moe`, matching HF's addition order). Gated DeltaNet uses Attention
Gym's chunked rule. Indexed attention uses causal SDPA while all keys are visible, then
selects key groups in bounded score slabs and runs paged sparse attention in ascending order
of the selected group IDs. Both mixers update the same caches decode reads. Only the last
prompt row needs vocabulary logits. Batched prefill follows the same model as the eager HF
oracle, but not its exact BF16 rounding or arbitrary top-k tie order. GDN state is saved at
each batched chunk's tip, not at every prompt token. Server preparation warms representative
batched prefill shapes (including one-token chunk tails), captures the short-prompt replay
graph on production megakernel backends (adding 2.84 MiB active GPU memory; 66 MiB reserved
by the PyTorch allocator), and captures decode before serving requests. In the original
batched-only implementation, preparation after loading took 38.0 s with a cold Inductor
cache or 10.3 s with a warm one (decode kernels already cached), and the first 30-token user
prompt took 0.10 s after cold-cache preparation.

**Prefill reproducibility.** With fixed weights, backend and verify width, token IDs, live
prefix, chunk boundaries, cache geometry, device and software/math settings on the tested
GB200 stack, batched prefill disables timing-based compiler choices and uses Inductor's
batch-invariant tiling for persistent reductions, so changing which prompt compiled first or
populated the Inductor cache does not change the FP32 last-logit bytes. Short-prompt replay
reuses its fixed-width captured CUDA graph and repeats the same FP32 last-logit bytes across
calls (whether selected automatically or forced). This is not bitwise equivalence between
replay and batched prefill, or across chunkings, eager vs batched arithmetic, one-token vs
block decode, hardware, or toolchains.

The default, `megakernel-spec`, also runs the checkpoint's [multi-token predictor](src/mega_decode/qwen4/mtp_kernel.py)
(MTP). Prefill updates its attention cache from the target's final residual streams. Each
decode graph replay drafts two tokens, verifies the current token and both drafts as a block,
then commits consecutive accepted drafts plus one target token. Sampled verification uses
[rejection sampling](src/mega_decode/megakernel/spec.py) against the **filtered target
distribution**. Even with `--draft-vocab`, only the draft is restricted: the target scores the
full vocabulary before applying top-k and top-p. With `--temperature 0`, the verifier simply
checks greedy token matches. Block arithmetic can round close logits differently from
single-token decode. To disable MTP without changing the sampling settings, select the plain backend:

```bash
uv run --locked mega-decode --model qwen4 --backend megakernel generate 'Explain a CUDA graph.'
```

**Measuring prefill on GB200.** The [prefill benchmark](examples/bench_qwen4_prefill.py)
times one fresh `megakernel-spec` request against the resident checkpoint with the full
524,288-token cache. Inputs are distinct contiguous passages of *Moby-Dick*; each contains an editorial note
halfway through and ends with a question about it. The timer includes uploading IDs, writing
the target and drafter caches, and the final vocabulary projection. It excludes loading,
tokenization, compilation and generation. The benchmark runs the server's startup
preparation, then warms each exact shape once before timing.

**Attention Gym pin check.** With the same GB200 reserved for six old/new pairs (three
warmed trials per process), 8K prefill ran at **71,706 → 70,306 input tok/s** and 32K at
**67,983 → 67,977 input tok/s** (`907c570` → this pin). At 8K the pooled median fell 1.95%,
but four of six pair medians favored the new pin, so these measurements do not establish
a repeatable change at that length. All six 32K pairs were within 0.42%. Both versions
produced identical full-vocabulary last-logit hashes at 2K, 8K, 32K and 128K. See
`attention_gym_main_pin` in the [raw measurements](examples/qwen4_prefill_gb200.json).

**Short-replay rollout.** The batched-only baseline was measured at `c0dbd9e` before
the evidence commit was rebased; its runtime source is identical to `9f17896` in this
history. In the matched six-trial AB/BA sweep, median GB200 input throughput moved from **21,079 → 21,477 tok/s at 2K** (+1.89%;
per-order medians 21,105 → 21,719 and 21,053 → 21,013), **72,511 → 72,796 at 8K** (+0.39%;
per-order medians 72,175 → 74,958 and 74,657 → 69,126), **68,313 → 68,219 at 32K** (−0.14%),
and **53,460 → 53,432 at 128K** (−0.05%). An earlier confirmation showed −3.1% / −2.0% at
2K / 8K, so there is no consistent long-path penalty or gain: long prompts run the same
batched arithmetic and produced identical FP32 last-logit hashes at all four lengths. At
128K the benchmark recovered **Mira Chen**. Because long-prompt math is unchanged from
`c0dbd9e`, the 2K/8K oracle checks carry forward identically: at 2K the first token matches
the FP32 reference and differs from BF16 eager (8 of the top 10 IDs overlap); at 8K it
matches both references (9 of the top 10 overlap with eager).

**Rejected FP32 MoE combine alternatives.** We tested accumulating the eight routed experts
in FP32 inside batched prefill and retained HF-ordered BF16 unchanged because no candidate
met both speed and FP32-agreement gates (all five candidates are recorded under
`current.moe_experiments` in the [raw measurements](examples/qwen4_prefill_gb200.json)). In
a matched 40-layer epilogue microbenchmark (8K / 32K medians), the shipped ordered combine
took 4.61 / 17.34 ms: a direct vectorized FP32 reduction took 44.72 / 177.23 ms (8 vs 1,024
output elements per CTA). Unrolling reached 4.21 / 15.57 ms but flipped the 2K top-1 token.
Separating the BF16 projections from the FP32 combine kept top-1 but took 4.73 / 17.53 ms;
whole prefill also slowed from 107.861 to 110.628 ms at 8K and from 478.835 to 479.546 ms
at 32K (independent AB/BA, six samples per version).

Against the streamed FP32 reference, that split reduced mean error at both lengths but
worsened 2K KL and 8K max error. These are full-vocabulary last-row comparisons;
KL is `KL(reference || measured)` in nats, and errors are absolute logit differences.

| Prompt | Prefill combine | Top-1 matches FP32 | KL | Max error | Mean error |
|---:|---|:---:|---:|---:|---:|
| 2K | Ordered BF16 (shipped) | yes | 0.00091 | 6.098 | 0.821 |
| 2K | Split FP32 (rejected) | yes | 0.01327 | 3.437 | 0.526 |
| 8K | Ordered BF16 (shipped) | yes | 0.04788 | 4.019 | 0.545 |
| 8K | Split FP32 (rejected) | yes | 0.01321 | 4.293 | 0.519 |

**Historical baseline and roofline.** The table and roofline breakdown below are the original
batched-prefill measurements, **before** fixing Inductor's compile-order dependence
(`9f17896`, measured in `c0dbd9e`): three old/batched pairs in alternating order, reported as
median input tokens/s.

| Prompt | `57c7e0d` (tok/s) | Batched (tok/s) | Speedup | % of dense compute roof | % of stage-model roof |
|---:|---:|---:|---:|---:|---:|
| 2K | 921 | 22,751 | 24.7× | 5.4% | 16.8% |
| 8K | 987 | 71,010 | 71.9× | 17.3% | 36.3% |
| 32K | 791 | 68,173 | 86.1× | 16.8% | 33.7% |
| 128K | 318 | 53,089 | 166.9× | 13.3% | 29.5% |

A matched check of the `9f17896` compiler fix alone (`c0dbd9e`) used the same prompts and
server preparation before and after, with two five-round runs per version in opposite order.
Median throughput was **76,629 → 76,655 tok/s at 8K** (+0.03%) and **68,581 → 68,698 at 32K**
(+0.17%). Both changes fall within the observed sample spread.

For the compute ceiling we count **2.824B active projection parameters per input token**
(including eight routed experts, the shared expert and MTP context); reuse of the MTP hidden
projection brings this to 2.8365B multiply-adds. Add the GDN recurrence, QK/PV on the selected
keys, group scoring, and the 513M-parameter head/final mixer on the last token only. This is
5.95–6.28 GFLOP/token. One [GB200](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
has a nominal dense BF16 peak of 2.50 PFLOP/s and 8 TB/s of HBM bandwidth. The measured routes
visit about 204–219 of 256 experts per layer per chunk: roughly 55–59 GB of BF16 projection
weights if read once, plus 1.03 GB for the head/mixer once per request. At 2K this gives a
weight-bandwidth ceiling of 292K tok/s, lower than the 420K compute ceiling; at 8K and above
the compute ceiling is lower. Only the n-gram rows looked up are compulsory traffic.

The long-prompt path **does not reach 40–50% of dense compute peak**. The stage model sums
optimistic time estimates for each operation, charging for intermediate activations as well
as weights and useful FLOPs. At 8K its ceiling is 196K tok/s, versus 411K tok/s for compute
alone. Routed and shared experts, including routing and gathers, cost 37 ms per 8K prompt; the indexed
path dominates at longer lengths (54% of measured time at 128K). In a 32K kernel trace,
selecting groups took 69 ms and attending to those groups took 111 ms. The stage model
assumes perfect selected-KV reuse, which irregular reads need not achieve. Faster fused
selection/attention or persistent launches would be additional kernel work. At 128K the
batched path used about 2.07 GiB above the model and allocated cache (120.79 GiB peak).

**Short chat turns replay through the decode megakernel.** The timings below are warm
milliseconds to prefill *only the new tokens*, after restoring a 256-token batched prefix
from the 2K benchmark prompt on the 524,288-token cache (median of five synchronized
`Chat.prefill` calls via [the short-turn benchmark](examples/bench_qwen4_resume.py)).
The fixed defaults (**48** tokens on plain `megakernel`, **96** on `megakernel-spec` at the
default 3-token verify width) are the **first measured lengths** where batched prefill beat
replay in the threshold-selection sweeps (`sel. replay` vs `sel. batched`), presented beside
the independent production `auto` confirmation runs:

| New tokens | Plain sel. replay | Plain sel. batched | Plain `auto` | Spec sel. replay | Spec sel. batched | Spec `auto` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.39 | 81.32 | 2.41 | 3.39 | 83.33 | 3.47 |
| 8 | 17.40 | 92.55 | 17.42 | 9.66 | 95.87 | 9.78 |
| 16 | 34.57 | 92.52 | 34.62 | 19.07 | 96.60 | 19.19 |
| 32 | 68.92 | 90.59 | 68.92 | 34.88 | 96.41 | 35.05 |
| 48 | 103.21 | 90.93 | 106.91 | 50.73 | 94.29 | 50.94 |
| 64 | 137.54 | 92.62 | 110.79 | 69.71 | 93.12 | 69.92 |
| 80 | 171.89 | 90.60 | 114.89 | 85.49 | 94.77 | 85.84 |
| 96 | 206.27 | 91.44 | 107.78 | 101.17 | 94.46 | 107.75 |
| 128 | 274.92 | 90.57 | 115.55 | 135.81 | 95.53 | 109.73 |

A one-token extension drops from ~81–99 ms (batched) to **2.41 ms** on plain and **3.47 ms**
on speculative, with zero Dynamo recompilations after server preparation (19 warmed graphs
on plain, 24 on speculative) and exact FP32 last-logit hash agreement between `auto` and the
selected forced route at every length. Because batched prefill's host-dispatch latency
varies across sessions, the fixed 48/96 defaults are measured choices rather than
universally fastest at the boundary: in the independent confirmation runs, forced batched
first beat forced replay at **64** on plain (at 48: replay 103.24 vs batched 111.76 ms) and
at **128** on speculative (at 96: replay 101.49 vs batched 114.93 ms; an earlier speculative
confirmation also crossed at 128, 101.24 vs 114.13 ms). The tradeoff is a second prefill
route with megakernel (single-token or block) rounding below the threshold, and batched
fallback near cache capacity when speculative block padding does not fit. The
[raw measurements](examples/qwen4_prefill_gb200.json) separate the current sweeps and
rejected MoE experiments from the historical baseline, profiles and roofline calculation.

To repeat one long-prompt sweep (with last-logit checks at 2K/8K and a continuation at 128K)
and the 256-token-prefix [short-turn sweep](examples/bench_qwen4_resume.py) (use
`--backend megakernel` for plain single-token replay):

```bash
curl -fL 'https://raw.githubusercontent.com/GITenberg/Moby-Dick--Or-the-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt' -o 2701-0.txt
uv run --locked python examples/bench_qwen4_prefill.py /path/to/snapshot 2701-0.txt qwen4-prefill.json --validate
uv run --locked python examples/bench_qwen4_resume.py /path/to/snapshot 2701-0.txt qwen4-resume.json --backend megakernel-spec
```

**Measured greedy decode speed on GB200.** One resident checkpoint, four non-stopping 64-token
replies (English code and prose, each with thinking off/high), a 512-token cache. Times
are median warm **ms per committed decode token**; speedup is plain time / speculative time.

| Implementation | Interleaved rounds | Plain | Speculative | Speedup |
|---|---:|---:|---:|---:|
| Attention Gym `dcc5cef9` (torch 2.17 nightly) | 7 | 2.149 ms | 1.650 ms | 1.30× |
| mega-decode `57c7e0d`, previous prefill (torch 2.15.0), two controls | 5 each | 2.169 / 2.168 ms | 1.660 / 1.665 ms | 1.307× / 1.302× |
| mega-decode `c0dbd9e`, batched-only prefill (torch 2.15.0) | 5 | 2.158 ms | 1.641 ms | 1.315× |
| [mega-decode, short-prompt replay](examples/qwen4_decode_gb200.json) (torch 2.15.0) | 5 | 2.161 ms | 1.652 ms | 1.308× |

All four benchmark prompts are 39–41 tokens, below both backends' short-replay thresholds,
so each replays them through its megakernel prefill graph. The plain and speculative
backends started from the same predicted token on all four prompts. Each reproduced its own
[committed IDs and per-step counts](examples/qwen4_trajectories.json) in every round,
matching the pre-batch `57c7e0d` trajectories identically; the two decode shapes can produce
different continuations. Plain committed 256 tokens in 256 steps. Speculation committed
257 in 118 steps (2.18 tokens/step), matching `57c7e0d` (versus 260 in 118, 2.20
tokens/step, with `c0dbd9e`'s batched-only prefill). Counts include the last replay's
overrun, not the first token from prefill. These are short-context decode times, not HTTP,
prefill or 524K-context latencies. To reproduce the
[trajectory and speed comparison](examples/bench_qwen4_decode.py) on the same checkpoint:

```bash
uv run --locked python examples/bench_qwen4_decode.py /path/to/snapshot/c06f0c19d9411aba77f8d5948f69ae825c7161cb --json-out qwen4-decode.json
```

**Sampled decode on GB200.** On the same four prompts, five interleaved warm rounds gave
these median times per committed decode token. Counts include the final replay, not the
prefill seed. All eight greedy trajectories and their commit counts matched both a clean
`396f4dd` run and the published fixtures.

| Policy | Plain ms/commit | Speculative ms/commit | Accepted drafts per verify step |
|---|---:|---:|---:|
| Greedy (`--temperature 0`) | 2.163 | 1.676 | 139 / 118 = 1.178 |
| Checkpoint sampling (1.0 / 20 / 0.95) | 2.226 | 1.762 | 142 / 117 = 1.214 |

Sampling cost about 3% on plain and 5% on speculative decode; sampled speculation was
1.26× as fast as sampled plain decode. Acceptance did not drop on these particular seeded
continuations. The [rounds and frequency tests](examples/qwen4_sampling_port_gb200.json)
use runtime `d5c0ff7` and pinned BF16 weights. To repeat them:

```bash
uv run --locked python examples/bench_qwen4_sampling.py /path/to/snapshot --rounds 5 --draws 2048 --json-out qwen4-sampling.json
```

**Which distribution does speculation reproduce?** It targets the filtered block-forward
logits, not a differently rounded one-token forward. At one fixed 58-token prefix and anchor,
2,048 seeds per sampler gave a permutation p-value of 0.166 for the first speculative commit
versus an ordinary draw **from the same block logits**. The speculative first- and conditional
second-token goodness-of-fit p-values were 0.608 and 0.730. Native plain versus speculative
decoding instead rejected equality (p = 0.0001): their theoretical first-token laws were
already 0.153 apart in total variation. Holding the prefill fixed reduced that difference to 0.013.

An [earlier 4,096-seed test](examples/qwen4_sampling_gb200.json) at this prefix found low
speculative first- and conditional second-token goodness-of-fit p-values (0.0056 and 0.0079). On [16,384 independent new seeds](examples/qwen4_sampling_confirmation.json)
they were 0.794 and 0.773; the same-logit comparison gave p = 0.221. We also
[copied the target logits inside the replay](examples/qwen4_sampling_replay_gb200.json),
before acceptance: all 24,576 full-vocabulary rows matched the independently computed
reference bit for bit across forward rewind, reverse rewind and fresh prefill. The two low
p-values did not recur in [two adjacent seed blocks or a random block](examples/qwen4_sampling_seed_cohorts_gb200.json).
This rules out a different replay logit for the tested seeds, not every possible source of
variation. The cohort check reports ten unadjusted omnibus tests and ten descriptive contrasts;
its last cohort is a subset of the 16,384-seed run. To reproduce the checks:

```bash
uv run --locked python examples/check_qwen4_sampling.py confirm /path/to/snapshot --json-out confirmation.json
uv run --locked python examples/check_qwen4_sampling.py replay /path/to/snapshot --json-out replay.json
uv run --locked python examples/check_qwen4_sampling.py seeds /path/to/snapshot --json-out seed-cohorts.json
```

**Cost per verify step, independent of acceptance.** At width 3 and a fixed prefix,
greedy took 3.689 ms per step and default sampling took 3.913 ms (+6.1%). Disabling top-k
while retaining nucleus sampling (`--top-k 0 --top-p 0.95`) requires a full-vocabulary sort:
4.721 ms/step (+27.9%). No allocator requests or device allocations/frees were observed
in 360 warmed replays per policy. The [compiler-output comparison](examples/qwen4_sampling_ptx.json)
also found byte-identical PTX for the production CuTeDSL kernels and both handwritten
MTP Triton kernels. GB10 was cross-compiled, not timed or run here.

An [earlier CUDA graph profile](examples/qwen4_sampling_step_gb200.json) explains the
optimization. Sorting even with top-k 20 took 4.792 ms against a 3.641 ms greedy control;
FP64 prefix sums, softmaxes and sorts accounted for 0.401, 0.312 and 0.171 ms. Selecting
candidate tiles by their maxima, counting all cutoff ties, then drawing a tile and a token
reduced that step to 3.858 ms against 3.643 ms greedy. Both draft filters and draws together
took 0.127 ms; target filtering, acceptance and replacement/bonus draw took 0.099 ms.

**Optional English/code draft vocabulary.** By default the drafter scores all 248,320
rows. In **Attention Gym**, the [96K shortlist](examples/draft_vocab/ids_comb-96.json)
reduced speculative decode to **1.586 ms/committed token** on that English/code workload
but was slower on Thai, Chinese and Russian prompts. The shipped benchmark uses the full
vocabulary. Leave the shortlist off unless it helps your workload. From the checkout:

```bash
uv run --locked mega-decode --model qwen4 --draft-vocab examples/draft_vocab/ids_comb-96.json generate 'Write a Python binary search.'
```

The [CPU selection recipe](examples/draft_vocab/choose_vocab.py) first ranks IDs observed in
target completions, then fills from independent corpus frequencies (ties by ID). The shipped
list has 11,302 IDs from completions and 87,002 more from a Wikipedia/code corpus; it contains
only IDs, not calibration text. To make your own, count Qwen4 token IDs separately for your
target completions and corpus, saving each histogram as `{"token_ids":[10,42],"counts":[3,1]}`.

```bash
uv run --locked python examples/draft_vocab/choose_vocab.py --target completions.json --corpus corpus.json --size 98304 my-ids.json
```

## Development

```bash
uv run --locked pytest tests/test_app.py -q  # CLI and Pi launcher, no model or GPU needed
uv run --locked pytest tests -n 6 -q
uv run --locked ruff check src tests examples
uv run --locked ruff format --check src tests examples
```

The Qwen4 developer CLI exposes all eight backends, including `reference`, `torch`,
`spec-torch`, `staged`, and `visit`. Run `uv run --locked python -m mega_decode.qwen4.chat --help`
for the options; omit `--prompt` for an interactive session. Use `--revision` there to
override the default Hub snapshot. Use `mega-decode --model qwen4 serve` for HTTP.

### Reusing decoder primitives

Choose the smallest device operation that matches the checkpoint. These CuTeDSL helpers
run inside the caller's kernel, not as separate launches.

| Operation | Shared primitive | Example |
| --- | --- | --- |
| Dense BF16 projection | [`multi_gemv.dense_tile`](src/mega_decode/megakernel/multi_gemv.py) consumes [`ring.load_boxes`](src/mega_decode/megakernel/ring.py) stages, with optional paired gate/up weights | [Glimmer target and DFlash](src/mega_decode/glimmer/layer.py) |
| Uncapped BF16 SwiGLU | [`regmath.swiglu`](src/mega_decode/megakernel/regmath.py) rounds both inputs, SiLU and the product separately | [Qwen4 experts](src/mega_decode/qwen4/moe_kernel.py) and Glimmer |
| BF16 dot products with custom layouts | [`multi_gemv.mma_unit`](src/mega_decode/megakernel/multi_gemv.py) takes two rows of packed A words and one of B | [Inkling draft QK](src/mega_decode/inkling/draft_backbone_kernel.py) and [Qwen4 indexed attention](src/mega_decode/qwen4/indexed_half.py) |
| Split attention | [`attention.split_scales`](src/mega_decode/megakernel/attention.py) merges log2 softmax statistics | [Inkling draft attention](src/mega_decode/inkling/draft_backbone_kernel.py) |

Keep the schedule, masking, cache updates and model-specific math in the family. For example,
Inkling softcaps its gate and up projections, so it cannot substitute the uncapped SwiGLU.
See the [shared package notes](src/mega_decode/megakernel/AGENTS.md) for launch epochs, cache
keys and the speculative driver.

### Validation

Fused Qwen4 kernel tests run on SM100 or GB10; some staged tests require SM100. Tests that compare against Hugging Face also need
Transformers with `qwen4_moe` (tested with source revision `cff9901b` on `PYTHONPATH` and
`USE_HUB_KERNELS=0`); neither that source nor real weights are needed for the CLI tests.
Use the no-tools Pi commands above for a real-checkpoint smoke test. To benchmark one
fixed-position decode step instead of a generated reply, run
`uv run --locked python -m mega_decode.qwen4.bench --schedule megakernel --json-out qwen4.json`
on an SM100 with the checkpoint. With an FP8 checkpoint, `torch_w8a16` is the captured
weight-only timing baseline. The W8A8 parity oracle runs separately, outside the timer.

The Pi model template and token-rate extension are adapted from
[Attention Gym](https://github.com/meta-pytorch/attention-gym/tree/f08d50c05b97aec0e47678ba146f576cbe7d06a4/attn_gym/warpdrive/examples/inkling_megakernel/pi) under the [BSD 3-Clause license](LICENSE).
