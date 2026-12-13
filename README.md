# mega-decode

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) or
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) locally with
[Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive).
Use either model from a terminal, a streaming HTTP client, or [Pi](https://pi.dev).

This is a single-user example for one GPU. The model runs in the same Python process as
the HTTP server. Pi is the client, so you can try the same decoder with or without an agent.

## Quick start (Inkling)

Inkling is the default, tested on a DGX Spark (GB10) running Linux. For Qwen4 on a GB200,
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

### Use it as a coding agent

Install Pi on your PATH (tested with Pi 1.10.0 and Node 22.19.0). For npm Pi, set `PI_NODE`
if the Node 22+ binary isn't first on your PATH. Try a no-tools prompt first:

```bash
npm install -g @earendil-works/pi-coding-agent
uv run --locked mega-decode pi --no-tools 'What is the capital of France?'
```

For an interactive session, run this **from the workspace you want Pi to edit**:

```bash
uv run --project /path/to/mega-decode --locked mega-decode pi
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
authentication. Don't expose it to the network. Temperature is fixed at startup, not
per request. Use `mega-decode --temperature 0 serve` for greedy decoding.

## How Inkling uses Warpdrive

[The runtime](src/mega_decode/runtime.py) configures Attention Gym's Inkling backend.
[The CLI](src/mega_decode/cli.py) connects it to the shell, HTTP and Pi. Inkling's kernels
and driver come from the pinned [Attention Gym implementation](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples).

1. **Prefill.** Reuse the cached prompt prefix. Fewer than 512 new tokens take the
   verify path; larger suffixes use [parallel PyTorch prefill](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/prefill.py)
   in chunks of at most 2,048 tokens, with FlexAttention and batched expert projections.
   Editing old messages or compacting a session can require a full prefill.
2. **Draft and verify.** The [DSpark drafter](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/draft.py)
   proposes three tokens. The [Inkling megakernel](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/megakernel.py)
   verifies the current token and all three proposals together. The default is temperature
   1.0 with [rejection sampling](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/megakernel/spec.py), inside a CUDA graph.
3. **Stream.** The [single-conversation server](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/serve.py)
   emits text, tool calls and token counts. Pi shows decode speed in the footer.

The default profile uses 131,072 context tokens, high reasoning effort and the Pi LoRA.
For a local merged Inkling checkpoint, use `mega-decode --checkpoint DIR pi`. This disables
the extra adapter and uses a 40,960-token context. Packed weights use the megakernel,
with speculative decoding when `mtp.safetensors` is present. Unpacked weights use the
PyTorch reference backend. All profiles require CUDA.

## Qwen4-35B-A3B

Qwen4 runs on **one SM100 CUDA GPU** (compute capability 10.0, tested on GB200), **not**
the DGX Spark. The bf16 checkpoint alone is about 106 GB; leave GPU memory for the caches
and workspace as well. Use the same `uv sync --locked` setup as above. The first run
fetches the [pinned checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb)
and compiles the kernels. To use a local snapshot, put `--checkpoint DIR` before the command.

```bash
uv run --locked mega-decode --model qwen4 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 pi --no-tools 'What is the capital of France?'
uv run --locked mega-decode --model qwen4 serve
```

Qwen4 defaults to the base checkpoint, no adapter, and a **524,288-token context**. On
`generate` and `serve`, use `--max-len` for a smaller cache, `--verify-tokens` for the
speculative block width (2, 3 or 4 tokens, including the anchor), and `--thinking` to
enable reasoning. For example: `mega-decode --model qwen4 serve --max-len 8192 --verify-tokens 3 --thinking`.
Pi starts with thinking off (the no-tools smoke above also ran with Pi 0.85.1).
The streaming endpoint at `127.0.0.1:8765` accepts
the same chat request as Inkling (use `"model":"qwen4-35b-a3b"`), including tool calls
and `reasoning_effort`. It caches one text conversation at a time; no images, video or
batching. As with Inkling, start interactive Pi in the workspace you want it to use.

**How it decodes.** Unlike Inkling, the [Qwen4 model code](src/mega_decode/qwen4) and its
[shared megakernel building blocks](src/mega_decode/megakernel) live here, on top of
Attention Gym's Warpdrive. The [plain decoder](src/mega_decode/qwen4/runner.py) splits
each layer into two cooperative launches: Gated DeltaNet or indexed attention, then a
mixture-of-experts MLP. The launches use Warpdrive [warp roles](https://github.com/meta-pytorch/attention-gym/blob/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/docs/warpdrive/roles.md)
to overlap tile loads and compute, and [tagged words](src/mega_decode/megakernel/tagged.py)
to pass intermediate values between thread blocks. Warpdrive's [compile cache](https://github.com/meta-pytorch/attention-gym/blob/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/docs/warpdrive/cache.md)
keys the compiled kernels on source, target and toolchain.

The default, `megakernel-spec`, also runs the checkpoint's [multi-token predictor](src/mega_decode/qwen4/mtp_kernel.py)
(MTP). Prompt suffixes of up to 2,048 tokens run through the target in blocks; only the
last block needs the LM head. Longer suffixes use chunked PyTorch prefill. Each decode
graph replay drafts two tokens, verifies the current token and both drafts as a block,
then commits the matching prefix plus one target token. The target always
verifies over the full vocabulary. Speculation is **greedy only** (`--temperature 0`).
Block arithmetic can round close logits differently from single-token decode. To disable
MTP or to sample, select the plain backend:

```bash
uv run --locked mega-decode --model qwen4 --backend megakernel generate 'Explain a CUDA graph.'
```

**Measured decode speed on GB200.** One resident checkpoint, four non-stopping 64-token
replies (English code and prose, each with thinking off/high), a 512-token cache. Times
are median warm **ms per committed decode token**; speedup is plain time / speculative time.

| Implementation | Interleaved rounds | Plain | Speculative | Speedup |
|---|---:|---:|---:|---:|
| Attention Gym `dcc5cef9` (torch 2.17 nightly) | 7 | 2.149 ms | 1.650 ms | 1.30× |
| [mega-decode run](examples/qwen4_decode_gb200.json) (torch 2.15.0) | 5 | 2.167 ms | 1.661 ms | 1.305× |

Both backends reproduced their respective source token IDs and per-step counts in every
round. Plain committed 256 tokens in 256 steps; speculation committed 257 in 118 steps.
Counts include the last replay's overrun, not the first token from prefill. These are
short-context decode times, not HTTP, prefill or 524K-context latencies. To reproduce the
[trajectory and speed comparison](examples/bench_qwen4_decode.py) on the same checkpoint:

```bash
uv run --locked python examples/bench_qwen4_decode.py /path/to/snapshot/c06f0c19d9411aba77f8d5948f69ae825c7161cb --json-out qwen4-decode.json
```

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
uv run --locked pytest -n 6 -q
uv run --locked ruff check src tests examples
uv run --locked ruff format --check src tests examples
```

The Qwen4 developer CLI exposes all seven backends, including `reference`, `torch`,
`spec-torch`, `staged`, and `visit`. Run `uv run --locked python -m mega_decode.qwen4.chat --help`
for the options; omit `--prompt` for an interactive session. Use `--revision` there to
override the default Hub snapshot. Use `mega-decode --model qwen4 serve` for HTTP.

Only the BF16 device helpers are vendored here. A future move of Inkling onto the shared
driver must re-vendor its quantization and flash-decoding helpers and their tests; see
[the shared package notes](src/mega_decode/megakernel/AGENTS.md).

Qwen4 kernel tests require an SM100 GPU. Tests that compare against Hugging Face also need
Transformers with `qwen4_moe` (tested with source revision `cff9901b` on `PYTHONPATH` and
`USE_HUB_KERNELS=0`); neither that source nor real weights are needed for the CLI tests.
Use the no-tools Pi commands above for a real-checkpoint smoke test. To benchmark one
fixed-position decode step instead of a generated reply, run
`uv run --locked python -m mega_decode.qwen4.bench --schedule megakernel --json-out qwen4.json`
on an SM100 with the checkpoint.

The Pi model template and token-rate extension are adapted from
[Attention Gym](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/pi) under the [BSD 3-Clause license](LICENSE).
