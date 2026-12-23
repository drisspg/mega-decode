# mega-decode

Run a local coding agent, chat in your terminal, or stream replies over HTTP on **one NVIDIA GPU**. Choose Muse Glimmer 1.5, Qwen4, or Inkling 2 Mini. 

im just having fun - no fancy quant tricks and focused 
on 1 user (up to a few subagents) speed. cause thats how I wanna use it!

## Quick start

On a **DGX Spark**, try Glimmer 1.5 with Meta’s NVFP4 weights:

```bash
git clone https://github.com/drisspg/mega-decode.git
cd mega-decode
uv run --locked mega-decode --model glimmer --precision nvfp4 --reasoning-effort low chat
```

The first run downloads tens of GB of weights from Hugging Face and compiles kernels. Once the prompt appears, type a message. Press **Ctrl-D** to quit.

glimmer appears highest quality from my vibes but tis a but slower

## Code with Pi cause you should 

[Pi](https://pi.dev) connects to a local server that mega-decode starts for you. With Node.js 22+ installed, try a prompt without giving the agent access to shell or file tools:

```bash
npm install -g @earendil-works/pi-coding-agent
uv run --locked mega-decode --model glimmer --precision nvfp4 pi --no-tools 'Write a Python function that finds the first unique character and test it.'
```

![Excerpts from two concurrent Pi requests on DGX Spark. Glimmer writes a Python function using Counter and tests four edge cases.](docs/pi-glimmer.png)

To let Pi edit files and run commands, start it **from the workspace you want it to edit**:

```bash
uv run --project /path/to/mega-decode --locked mega-decode --model glimmer --precision nvfp4 pi
```

[Pi setup and permissions](docs/usage.md#using-pi-as-a-coding-agent)

## Choose a model

| Model guide | Chat command | Drafter |
| --- | --- | --- |
| [Inkling 2 Mini](docs/models/inkling.md) (default) | `uv run --locked mega-decode chat` | DSpark |
| [Muse Glimmer 1.5 30B](docs/models/glimmer.md) | `uv run --locked mega-decode --model glimmer --precision nvfp4 chat` | DFlash-2 |
| [Qwen4-35B-A3B](docs/models/qwen4.md) | `uv run --locked mega-decode --model qwen4 chat` | DFlash-2 (solo FP8 on Spark and B200-class GPUs) or MTP |

All three support text and tool calls. Glimmer also [reads images](docs/usage.md#images). It defaults to BF16 if you omit `--precision nvfp4`. Qwen4 defaults to FP8.

## Other ways to run

- **One reply with timing:** `uv run --locked mega-decode generate 'Explain speculative decoding in two sentences.'`
- **Local HTTP server:** `uv run --locked mega-decode serve` starts a streaming endpoint on `127.0.0.1:8765`. [Try a request or enable batching](docs/usage.md#streaming-http-server).
- **Tune memory and sampling:** [Context lengths, KV cache, temperature, and verification width](docs/usage.md#choosing-how-to-decode).

## How it works

Reading the weights can dominate the time it takes to generate a token. mega-decode uses [Warpdrive](https://github.com/meta-pytorch/attention-gym/tree/0aa11a00b6d3043de92421610665f8720c5a2e04/attn_gym/warpdrive) to fuse layer operations into fewer GPU launches. A drafter proposes tokens so the main model can check several in one pass over its weights.

[Inside a Glimmer layer](docs/glimmer-internals.md) · [Development and testing](docs/development.md) · [Verification commands](AGENTS.md) · [Kernel contracts](src/mega_decode/megakernel/AGENTS.md)

## License

The Pi model template and token-rate extension are adapted from Attention Gym's `attn_gym/warpdrive/examples/inkling_megakernel/pi` at [f08d50c0](https://github.com/meta-pytorch/attention-gym/commit/f08d50c05b97aec0e47678ba146f576cbe7d06a4) under the [BSD 3-Clause license](LICENSE).
