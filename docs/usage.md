[← Back to README](../README.md)

# Usage, Pi & HTTP Server

## Hardware & GPU Selection

Use Linux (x86-64 or Arm64) on a **DGX Spark** (GB10, SM121) or an **SM100 GPU** (such as B200 or GB200). The fused kernels use hardware features specific to these GPUs, and even the reference backends require CUDA.

- All three families also accept **SM103** (GB300) and use the SM100 schedules with an `sm_103a` compile target. This dispatch is untested on real GB300 hardware.
- All three models support text and tool calls, not images or video.
- A model loads on the GPU current at launch, so pick one with `CUDA_VISIBLE_DEVICES`. On mixed hosts, check [Qwen4's GDN prefill target](models/qwen4.md#options--behavior).
- Weights, KV cache, and workspace must fit in GPU memory together. Use `--max-len` to save memory when you don't need the full default context.

| Model | `--model` | HTTP model ID | Default cache outside Pi | Default cache in Pi |
| --- | --- | --- | --- | --- |
| [Inkling 2 Mini](models/inkling.md) | `inkling` *(default)* | `inkling-2-mini` | 131,072 | 131,072 |
| [Muse Glimmer 30B](models/glimmer.md) | `glimmer` | `muse-glimmer-30b` | 131,072 | 131,072 |
| [Qwen4-35B-A3B](models/qwen4.md) | `qwen4` | `qwen4-35b-a3b` | 32,768 (Spark) / 524,288 (SM100/103) | 131,072 |

These defaults apply to the built-in Hub checkpoints.

## Terminal Modes

- `generate` streams one reply (up to 512 output tokens by default) and reports prompt processing time and decode speed.
- `chat` keeps the model and conversation resident in memory, replying until a stop token or the cache limit. Press Enter on an empty line or Ctrl-D to quit.
- Both commands accept `--max-tokens` to cap each reply.

```bash
uv run --locked mega-decode generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode chat
uv run --locked mega-decode --model glimmer generate 'What is the capital of France?'
uv run --locked mega-decode --model glimmer --precision nvfp4 chat
uv run --locked mega-decode --model qwen4 --temperature 0 chat
```

## Choosing How to Decode

Put model and sampling options **before** `generate`, `chat`, `serve`, or `pi`. Put cache and verification options **after** the command:

```bash
uv run --locked mega-decode --model qwen4 --temperature 0 serve --max-len 8192 --verify-tokens 3 --thinking
```

| Option | Placement | Behavior |
| --- | --- | --- |
| `--checkpoint DIR` | before command | Load a local snapshot for the selected model. A Glimmer snapshot's `config.json` declares BF16 or ModelOpt NVFP4/FP8 weights. |
| `--precision P` | before command | Pick a Hub checkpoint: Qwen4 `fp8` (default) or `bf16`; Glimmer `bf16` (default) or `nvfp4` ([NVIDIA's NVFP4/FP8 release](models/glimmer.md#nvidia-nvfp4--fp8-checkpoint)). Omit it with `--checkpoint`. |
| `--temperature T` | before command | `0` selects greedy decoding **without disabling speculation**. Inkling and Glimmer default to `1.0` with filters off; Qwen4 uses its checkpoint settings. |
| `--top-k K`, `--top-p P` | before command | At positive temperatures, `--top-k` filters by logit rank, then `--top-p` keeps tokens until reaching probability mass `P`. `--top-k 0 --top-p 1` disables both. |
| `--backend NAME` | before command | `megakernel` runs target-only decode (one token per step). The default `megakernel-spec` uses a drafter to propose candidate tokens. |
| `--verify-tokens K` | after command | Speculative block width (current token plus **K − 1** drafts); only valid with `megakernel-spec`. Each step produces 1 to K tokens; wider blocks only help when enough drafts are accepted. |
| `--paged-kv` | `serve`, `pi` | Experimental CUDA virtual paging for target and draft K/V. Requires multiple sessions. |
| `--sessions N` | `serve`, `pi` | Keep up to N conversation histories on the GPU. Pi defaults to the memory budget alone; `serve` defaults to 1. Requests still run one at a time. |
| `--max-len N` | after command | Total cache capacity for prompt, history, and reply. Prefill reuses the cache when the new prompt extends cached tokens; editing earlier turns or compacting a session can force a full prefill. |

At positive temperatures, [rejection sampling](../src/mega_decode/megakernel/spec.py) uses the target's filtered probabilities for the block. Block and single-token operations can round differently, so even greedy replies can differ between backends.

## Using Pi as a Coding Agent

Install [Pi](https://pi.dev) on your `PATH`. The npm package requires Node 22 or later; set `PI_NODE` to the Node executable if it isn't first on your `PATH`.

Try a no-tools prompt first:

```bash
npm install -g @earendil-works/pi-coding-agent
uv run --locked mega-decode pi --no-tools 'What is the capital of France?'
```

Pi can run shell commands and edit files with your permissions. Start it **from the workspace you want it to edit**, use a disposable workspace for experiments, or pass `--no-tools`:

```bash
uv run --project /path/to/mega-decode --locked mega-decode pi
uv run --project /path/to/mega-decode --locked mega-decode --model qwen4 pi
uv run --project /path/to/mega-decode --locked mega-decode --model glimmer pi
```

- The launcher starts its own model server on a fresh loopback port and runs Pi with your default Pi config (`PI_CODING_AGENT_DIR` or `~/.pi/agent`) in a temporary overlay — keeping mutable files like `settings.json` isolated from your real config, clamping oversized compaction reserves to the server's cache, disabling `codemode` by default (pass `--codemode` to keep it), replacing `models.json` for the local server, and loading the `tok_s.ts` latency and decode-speed extension. No separate `serve` process is needed.
- Interactive sessions and `serve.log` live under `$XDG_STATE_HOME/mega-decode` (default `~/.local/state/mega-decode`).
- Exit Pi to release the GPU (an in-flight prefill may need to finish first).

## Streaming HTTP Server

```bash
uv run --locked mega-decode serve
```

From a second terminal:

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

- **Single-request SSE:** The server handles one request at a time and always streams server-sent events. Send the conversation history in `messages` on each turn.
- **No authentication:** Keep it bound to loopback.
- **Virtual paging:** `mega-decode --model qwen4 pi --paged-kv` remaps the GPU pages behind the same K/V addresses between requests. The active cache still reserves its full capacity. Parked histories keep whole pages covering their prefixes, not shared copies of common prompts. Other state (including recurrent and indexer tensors) still uses snapshots. Mapping pages can cost more than copying them; the default is unchanged.
- **Alternating histories:** `mega-decode --model qwen4 pi` lets a main agent and helpers take turns automatically. Use `--sessions 1` to disable snapshots. Send the full history as usual; there is no session ID. On a switch, the server copies the used cache rows and recurrent state on the GPU and restores them in place on return. Weights and CUDA graphs stay shared. Snapshots share a budget of half the GPU memory free after warmup, including both copies during a switch. Longer histories may not fit. The server evicts the least recently used inactive history first; a miss rebuilds the prompt. Extending the same history continues it, not a separate fork. This is a cache for a single trusted user, not client isolation or parallel decoding.
- **Switching models:** Restart with `--model` before `serve` and send the matching HTTP model ID from the table above.
- **Startup-fixed sampling:** The server ignores `temperature`, `top_k`, and `top_p` in requests (including requests from Pi). Requests may override `reasoning_effort`.
