[← Back to README](../README.md)

# Usage, Pi & HTTP Server

## Hardware & GPU Selection

Use Linux (x86-64 or Arm64) on a **DGX Spark** (GB10, SM121) or an **SM100 GPU** (such as B200 or GB200). The fused kernels use hardware features specific to these GPUs, and even the reference backends require CUDA.

- All three families also accept **SM103** (GB300) and use the SM100 schedules with an `sm_103a` compile target. Glimmer 1.5 ran on GB300 and, with NVFP4, on GB10. SM100 coverage is offline only ([hardware coverage](models/glimmer.md#hardware-coverage)). For Inkling and Qwen4, the GPU tests exercise this dispatch on GB300.
- All three models support text and tool calls, and take [images](#images) through `pi` and `serve`. None takes video.
- A model loads on the GPU current at launch, so pick one with `CUDA_VISIBLE_DEVICES`. On mixed hosts, check [Qwen4's GDN prefill target](models/qwen4.md#options--behavior).
- Weights, KV cache, and workspace must fit in GPU memory together. Use `--max-len` to save memory when you don't need the full default context.

| Model | `--model` | HTTP model ID | Default cache outside Pi | Default cache in Pi |
| --- | --- | --- | --- | --- |
| [Inkling 2 Mini](models/inkling.md) | `inkling` *(default)* | `inkling-2-mini` | 131,072 | 131,072 |
| [Muse Glimmer 1.5 30B](models/glimmer.md) | `glimmer` | `muse-glimmer-1.5-30b` | 131,072 | 524,288 with automatic speculative batching and paging (default); 131,072 otherwise |
| [Qwen4-35B-A3B](models/qwen4.md) | `qwen4` | `qwen4-35b-a3b` | 32,768 (Spark) / 524,288 (SM100/103) | 131,072 |

These defaults apply to the built-in Hub checkpoints. For Glimmer Pi, `--checkpoint`, `--sessions`, `--batch-size`, `--no-paged-kv` or target-only decode selects the smaller default. Set `--max-len` after `pi` to override either default.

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

Put model, sampling and `--kv-cache` options **before** `generate`, `chat`, `serve`, or `pi`. Put `--max-len` and `--verify-tokens` **after** the command:

```bash
uv run --locked mega-decode --model qwen4 --temperature 0 serve --max-len 8192 --verify-tokens 3 --thinking
```

| Option | Placement | Behavior |
| --- | --- | --- |
| `--checkpoint DIR` | before command | Load a local snapshot for the selected model. Glimmer reads the target precision from `config.json`, rejects Glimmer 1.0 targets and, for speculative decoding, [checks the assistant against the target](models/glimmer.md#local-checkpoints). |
| `--precision P` | before command | Pick a Hub checkpoint: Qwen4 `fp8` (default) or `bf16`; Glimmer `bf16` (default) or `nvfp4` ([Meta's NVFP4 release](models/glimmer.md#meta-nvfp4-checkpoint)). Omit it with `--checkpoint`. |
| `--temperature T` | before command | `0` selects greedy decoding **without disabling speculation**. Inkling and Glimmer default to `1.0` with filters off; Qwen4 uses its checkpoint settings. |
| `--top-k K`, `--top-p P` | before command | At positive temperatures, `--top-k` filters by logit rank, then `--top-p` keeps tokens until reaching probability mass `P`. `--top-k 0 --top-p 1` disables both. |
| `--reasoning-effort E` | before command | Inkling and Glimmer only. Glimmer accepts `low`, `medium`, `high` (default) or `xhigh`; see the [Inkling guide](models/inkling.md) for its levels. |
| `--kv-cache F` | before command | KV cache storage: `auto` (default, `bf16` for now), `bf16` or `nvfp4`. `nvfp4` applies only to Glimmer's NVFP4 checkpoint and stores its full-attention layers in [NVFP4](models/glimmer.md#nvfp4-kv-cache); other models and checkpoints refuse it. |
| `--backend NAME` | before command | `megakernel` runs target-only decode (one token per step). Speculation defaults to `megakernel-spec` except for [single-request Qwen4 FP8](models/qwen4.md#options--behavior) on Spark (including `pi --sessions`) and on B200-class GPUs (outside Pi), which uses `dflash2`. |
| `--verify-tokens K` | after command | Speculative block width (current token plus **K − 1** drafts); only valid with `megakernel-spec` or `dflash2`. Each step produces 1 to K tokens; wider blocks only help when enough drafts are accepted. |
| `--batch-size N` | `serve`, `pi` | Fix the number of concurrent decode slots. Defaults to target-only unless you also select `--backend megakernel-spec`. See [batch limits](#streaming-http-server). |
| `--paged-kv` | `serve`, `pi` | On by default for automatic Pi batching. Use `pi --no-paged-kv` to disable it. Fixed batches and multiple serial sessions opt in with `--paged-kv`. |
| `--sessions N` | `serve`, `pi` | Keep up to N conversation histories on the GPU. Select serial requests with a history limit. `serve` defaults to 1. |
| `--max-len N` | after command | Total cache capacity for prompt, history, and reply. Glimmer supports up to 1,048,576 tokens if memory permits, and no more than a local checkpoint's `max_position_embeddings`. Serial prefill reuses the cache when the new prompt extends cached tokens; editing earlier turns or compacting a session can force a full prefill. |

At positive temperatures, [speculation](../src/mega_decode/megakernel/spec.py) samples from the target's filtered probabilities for the block, by rejection sampling or by matching fixed drafts against the target's own draws. Block and single-token operations can round differently, so even greedy replies can differ between backends.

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

## Images

Inkling 2 Mini, Qwen4 and Glimmer 1.5 read screenshots, photos and other pictures. In Pi, paste or attach one, or ask Pi to open an image file. To attach a file to a one-shot prompt, write `@` before its path:

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 pi @screenshot.png 'What is the order total?'
```

Over HTTP, put an `image_url` part with a base64 data URL anywhere in a message's `content` list:

```bash
uv run --locked mega-decode --model glimmer --precision nvfp4 serve
```

```bash
printf '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}},{"type":"text","text":"What does this show?"}]}]}' "$(base64 -w0 screenshot.png)" |
  curl -N http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

- **Formats:** PNG, JPEG, WebP and GIF. An animation counts as its first frame. A photo is turned upright by its EXIF orientation, and transparency is composited on a checkerboard for Inkling or on white for Glimmer and Qwen4.
- **Size:** Pi first shrinks images to at most 2,000 pixels a side. Inkling pads to whole 40 × 40 pixel tokens and rejects images over 4,096 tokens. Glimmer resizes to a 28 × 28 pixel grid (up to 4,096 tokens); Qwen4 uses 32 × 32 pixels per token (up to 16,384). Images and text must fit in the context together.
- **Limits:** 64 million pixels per image, 128 images per request and 256 MiB per request body. A longer body gets a 413. A malformed or oversized image, a remote `http(s)` URL or a part of another type gets a 400 that says why.
- **History:** Send every image again with the rest of the conversation. An unchanged image is matched by its bytes and reuses the cache as text does. A changed one never reuses the old image's cache.
- **Memory and speed:** The first image loads the vision tower. [Glimmer's guide](models/glimmer.md#images) has the measurements.

If startup disables images for a local checkpoint, the server still serves text and rejects image requests with HTTP 400. Errors during tower loading or encoding are reported in the response stream.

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

- **Streaming:** FastAPI accepts requests asynchronously and always streams server-sent events. Send the full conversation history in `messages` on each turn. By default, `serve` decodes one request at a time. With automatic or fixed batching, prompt rendering can overlap, but the scheduler receives requests in the order their bodies finished arriving. A lone request never waits for more clients. For an uncached prompt over 1,024 tokens, automatic batching on Qwen4 and Inkling can wait up to 8 ms for prompts already rendering. This lets the scheduler save a shared prefix before the requests diverge.
- **Concurrent agents:** Run `uv run --locked mega-decode --model qwen4 pi` (or choose `inkling` or `glimmer`). With the default speculative backend, Pi captures the solo and batch decode graphs before opening the server. Cold compilation takes longer at startup. A lone request uses the solo graph. On overlap, the request moves its committed history into a batch slot and feeds the last emitted token again. Glimmer feeds that token through the batch decode graph because prefilling it alone can round its K/V differently and change later greedy tokens. Up to four requests decode together in FIFO admission order. The scheduler uses the smallest compatible captured graph, including a three-request graph. It can move remaining requests into lower slots. Qwen4 and Inkling can return a lone speculative stream to solo with at least 12 tokens of budget left. A target-only batch cannot resume a discarded draft history.
- **Returning agents:** Send the full history. The scheduler matches exact token prefixes and restores the longest compatible history, even in a different slot or on the solo graph. It prefers the previous slot if free, without delaying another request. It prefills only the remaining tokens, including the tool result. At a length limit it may refeed the last generated token. Edits, eviction, interrupted turns, or a missing draft history can require a full prefill. An ambiguous rendered history uses the client's own prompt. Independent slots never share writable state.
- **Prefill:** While other streams are active, the scheduler runs one decode step between prompt chunks of at most 1,024 tokens (512 on Glimmer’s DGX Spark NVFP4 prefill path). A chunk can still pause active streams. Fixed-width graphs also compute idle rows. Different reduction orders can change individual tokens, even at temperature zero.
- **Memory:** Automatic batching sizes the slots from free memory at startup, leaving a quarter for prefill, scratch and the OS. Inkling fits as many concurrent requests as possible (up to four) before reserving draft histories. It can use shorter slots if the prompt, reply limit and verifier fit. Larger requests keep the full solo context and wait for the batch to drain. When concurrent decode is unavailable, requests run serially.
- **Fixed batches:** Use `--batch-size N` with `serve` or `pi` to skip the solo path. Each slot reserves a full context in addition to the startup chat. Reduce `--max-len` to save memory. Do not combine batching with multiple `--sessions`. Speculative Glimmer batches require each target layer's K and V offsets to fit int32. Eight slots of 1,048,576 positions reach that limit and are rejected with `--batch-size`. Automatic batching uses at most four slots and falls back to serial decode if the target batch is unsupported.
- **Speculation:** Automatic Pi batches use the loaded drafter when memory and the device allow. Startup prints which agent counts keep it, for example `Concurrent decode: drafts for 2 agents; target-only for 3, 4 agents`. Qwen4 verifies two tokens per agent for up to four agents. With paging, Qwen4 prefers fewer slots with complete draft histories so returning workers can resume on the solo graph. Without paging, it can switch to target-only decode on promotion. Inkling verifies up to four tokens per agent for a pair and two per agent for three or four agents, with sampling and with greedy decoding. Adjacent slots share a draft backbone when it fits; the sampled prediction head runs across slots, while context updates remain independent. Glimmer batches both draft and verification for up to four agents on Spark, subject to memory. Additional requests queue. For fixed paired speculation use e.g. `uv run --locked mega-decode --model inkling --backend megakernel-spec serve --batch-size 2 --max-len 32768`. Fixed speculative batches default to two verification tokens per slot. Sampling and greedy decoding both work.

| Model | Fixed slots | Speculative limits |
| --- | --- | --- |
| Qwen4 | 2–4 | Two verification tokens per slot, up to eight rows in one block. |
| Inkling | 1–8 | DSpark drafts per slot. The verifier shares a visit when the rows fit, including 2 × 4, 3 × 2 and 4 × 2 on Spark. Larger blocks can run one slot at a time. |
| Glimmer | Any positive count that fits in memory for target-only decode | DFlash-2 reserves 16 rows per slot even with shorter verification (up to four slots on Spark). On B200-class GPUs, `--verify-tokens 16` lets one to four slots [share a target weight pass](models/glimmer.md#batched-verification). This is the limit for packed BF16; use `--verify-tokens 8` for larger BF16 batches on the portable kernel. |

- **No authentication:** Keep it bound to loopback.
- **History storage:** A request uses the same cache for prefill and decode. A slot is a place to run it, not a session ID. On a graph change the scheduler moves the committed prefix, not rejected speculative rows. Before an idle batch replay can overwrite a finished turn, the scheduler parks its state. With dynamic paging, the scheduler swaps the finished turn's pages for idle backing in one operation across all planes. Completed turns and prompt checkpoints share a byte budget of half the free GPU memory after capture, not a fixed number of turns. A page shared by several saved histories counts once. The scheduler evicts the least recently used saved histories first, including when growth needs more memory. If a snapshot cannot fit, a later request recomputes it.
- **Shared prompts:** Qwen4 and Inkling can save a checkpoint where a prompt diverges from a saved turn or the next queued request. This requires at least 1,024 shared tokens beyond the restored prefix. Later helpers can resume there with their own writable state. Without a known branch, a batch can save the first 1,024 tokens at a chunk boundary. Glimmer can reuse a queued sibling’s prefix at an existing decode yield, without splitting a chunk at the point of divergence. Solo skips this extra split. Reuse requires an exact token match and a nonempty suffix.
- **Dynamic paging:** Automatic Pi batching grows CUDA KV caches on demand. Use `pi --no-paged-kv` to preallocate them instead. The graphs keep their virtual addresses. On a graph change, compatible KV pages trade places with the destination's idle pages instead of copying their contents. Private dense state still moves by copy. Without paging the scheduler copies the used rows. Paging does not raise the context limit. Remapping costs time, and running out of physical memory after eviction can still stop the server.
- **Page sharing:** At an exact checkpoint, each append-only target plane shares its complete pages read-only and copies the remaining tokens. For example, a 2 MiB page at 512 bytes per token holds 4,096 tokens. At a split after 8,527 tokens, 8,192 are shared and 335 copied per row. A shorter prefix than one page is copied in full. Glimmer's DFlash and Inkling's DSpark can share committed pages too. Qwen4's MTP rewrites the predecessor, so its pages stay private, as does recurrent state. Each plane uses its own row size. Rows whose full capacity is not page-aligned keep dense backing.
- **Sliding attention:** Dynamic paging releases whole pages outside each local layer's window, allowing for the current prefill chunk and speculative writes. Glimmer uses 2,048 tokens for its 39 local layers and five DFlash layers. Inkling uses 1,024 for 40 of 48 target visits at the default loop count and two of three DSpark layers. Full attention retains the entire prefix. Qwen4 pages its raw index keys but keeps all positions because its index can select distant tokens. These storage choices don't change the attention mask or context limit.
- **Page growth:** Aligned rows start with space for warmup and grow before prefill and speculative writes. Qwen4 also backs MTP's last page for a dummy write. Glimmer's prefill warmup backs the startup chat's first `min(--max-len, 2064)` positions. Without a known fork or restored prefix, paged prompts longer than 8,192 tokens can save a checkpoint there. Extra prefill boundaries can change rounding. Explicit serial `--sessions N` with N > 1 uses history swapping, not dynamic growth.
- **Alternating histories:** `mega-decode --model qwen4 pi --sessions 2` keeps two histories and serves them serially. Use `--sessions 1` to disable snapshots. Send the full history as usual; there is no session ID. On a switch, the server copies the used cache rows and recurrent state on the GPU and restores them in place on return. Weights and CUDA graphs stay shared. Snapshots share a budget of half the GPU memory free after warmup, including both copies during a switch. Longer histories may not fit. The server evicts the least recently used inactive history first; a miss rebuilds the prompt. Extending the same history continues it, not a separate fork. This is a cache for a single trusted user, not client isolation or parallel decoding.
- **Switching models:** Restart with `--model` before `serve` and send the matching HTTP model ID from the table above.
- **Startup-fixed sampling:** The server ignores `temperature`, `top_k`, and `top_p` in requests (including requests from Pi). Requests may override `reasoning_effort`.
