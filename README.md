# mega-decode

**Low-latency, single-GPU decode megakernels for local LLM inference.**

Run one conversation at a time with minimal token-to-token latency — in the terminal, over a streaming HTTP endpoint, or as a local coding agent with [Pi](https://pi.dev).

For batch-1 decode, the GPU can spend much of each step reading model weights. `mega-decode` uses [Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/0aa11a00b6d3043de92421610665f8720c5a2e04/attn_gym/warpdrive) to fuse layer work into fewer launches, paired with speculative decoding to verify multiple candidate tokens per pass over the weights.

## Supported Models

| Model | `--model` | Speculation | Default Cache (outside Pi) | Guide |
| --- | --- | --- | --- | --- |
| **Inkling 2 Mini** | `inkling` *(default)* | DSpark (width 4) | 131,072 | [Inkling guide](docs/models/inkling.md) |
| **Muse Glimmer 1.5 30B** (BF16, or Meta NVFP4 with `--precision nvfp4`) | `glimmer` | DFlash-2 (width 16) | 131,072 | [Glimmer guide](docs/models/glimmer.md) |
| **Qwen4-35B-A3B** | `qwen4` | MTP (width 3) | 32,768 (Spark) / 524,288 (SM100/103) | [Qwen4 guide](docs/models/qwen4.md) |

Cache defaults apply to built-in Hub checkpoints; Pi defaults to 131,072 tokens for all three models. Glimmer supports up to 1,048,576 tokens with `--max-len` if memory permits.

**Requirements:** Linux (x86-64 or Arm64) · **SM100** (B200 / GB200) or **DGX Spark** (GB10, SM121) · CUDA 13.2-compatible driver · Python 3.12–3.13 · Git, a C compiler, and [uv](https://docs.astral.sh/uv/). All three models support text and tool calls (no image or video) on one GPU (`CUDA_VISIBLE_DEVICES`).

SM103 (GB300) selects the same schedules as SM100 and compiles for `sm_103a`. Glimmer 1.5 was verified on GB300 and, with NVFP4, on GB10. Its SM100 kernels have only been compiled offline ([hardware coverage](docs/models/glimmer.md#hardware-coverage)).

## Quick Start

```bash
git clone https://github.com/drisspg/mega-decode.git
cd mega-decode
uv sync --locked
uv run --locked mega-decode generate 'Explain speculative decoding in two sentences.'
```

The first run downloads weights from Hugging Face (allow tens of GB) and compiles kernels.

### Ways to Run

**Terminal chat & model switching**

```bash
uv run --locked mega-decode chat
uv run --locked mega-decode --model glimmer generate 'What is the capital of France?'
uv run --locked mega-decode --model glimmer --precision nvfp4 chat
uv run --locked mega-decode --model qwen4 --temperature 0 chat
```

**Coding agent with [Pi](https://pi.dev)** *(requires Node 22+; can run shell commands and edit files with your permissions — use a disposable workspace or `--no-tools`)*

```bash
npm install -g @earendil-works/pi-coding-agent

# Safe smoke test without tools
uv run --locked mega-decode pi --no-tools 'What is the capital of France?'

# Run from the workspace you want Pi to edit (starts its own local server)
uv run --project /path/to/mega-decode --locked mega-decode --model glimmer pi
```

**Streaming HTTP server** *(minimal OpenAI-compatible SSE, loopback only, no auth, serial by default; [batching options](docs/usage.md#streaming-http-server))*

```bash
uv run --locked mega-decode serve
```

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

> **Option order:** Put model and sampling flags **before** the command, and cache or verification flags **after** it:
> `mega-decode --model qwen4 --temperature 0 serve --max-len 8192 --verify-tokens 3 --thinking`

## Documentation

| Topic | What's inside |
| --- | --- |
| **[Usage, Pi & HTTP Server](docs/usage.md)** | CLI flags, sampling & speculation, `--max-len`, `--kv-cache`, Pi launcher details, HTTP model IDs & caveats |
| **[Inkling 2 Mini](docs/models/inkling.md)** | Default Pi adapter, reasoning effort, DSpark widths, parallel prefill, Varloop & GB200 replay |
| **[Muse Glimmer 1.5 30B](docs/models/glimmer.md)** | BF16 or Meta NVFP4 target with matching DFlash-2 assistant, what a speculative step launches, NVFP4 KV cache, context limits, hardware coverage & GB300 measurements |
| **[Qwen4-35B-A3B](docs/models/qwen4.md)** | FP8 / BF16 checkpoints, thinking mode, MTP widths, prefill vs. decode numerics, draft vocab & benchmarks |
| **[Inside a Glimmer Layer](docs/glimmer-internals.md)** | Capturing and inspecting Warpdrive IKET traces (`waits.html`, `roles.html`, Perfetto timelines); the DFlash-2 draft layer schedules |
| **[Development](docs/development.md)** | Architecture, local verification (`tools.verify`), and [reusing CuTeDSL primitives](docs/development.md#reusing-decoder-primitives) |

See [AGENTS.md](AGENTS.md) for the verification quick reference and [the shared megakernel notes](src/mega_decode/megakernel/AGENTS.md) for device and launch contracts.

## License

The Pi model template and token-rate extension are adapted from Attention Gym's `attn_gym/warpdrive/examples/inkling_megakernel/pi` at [f08d50c0](https://github.com/meta-pytorch/attention-gym/commit/f08d50c05b97aec0e47678ba146f576cbe7d06a4) under the [BSD 3-Clause license](LICENSE).
