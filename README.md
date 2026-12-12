# mega-decode

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) locally with
[Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive)
and use it from a terminal, a streaming HTTP client, or [Pi](https://pi.dev).

This is a single-user example for one GPU. The model runs in the same Python process as
the HTTP server. Pi is the client, so you can try the same decoder with or without an agent.

## Quick start

Tested on a DGX Spark (GB10) running Linux. Use a CUDA 13.2-compatible driver,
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

Install Pi on your PATH (tested with Pi 1.10.0, Node 22.19.0 or newer). Try a no-tools prompt first:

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

## Where Warpdrive fits

[The runtime](src/mega_decode/runtime.py) configures Attention Gym's Inkling backend.
[The CLI](src/mega_decode/cli.py) connects it to the shell, HTTP and Pi. The lockfile
pins the [Attention Gym implementation](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples) rather than copying CUDA kernels here.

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

## Development

```bash
uv run --locked pytest -n 4 -q
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
```

The tests run without loading a model. Use the no-tools Pi command above for a GPU smoke test.
The Pi model template and token-rate extension are adapted from
[Attention Gym](https://github.com/meta-pytorch/attention-gym/tree/11ab2818cb5e9d55abf1a38ba4a9d04c20b362c9/attn_gym/warpdrive/examples/inkling_megakernel/pi) under the [BSD 3-Clause license](LICENSE).
