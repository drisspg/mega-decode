[← Back to README](../../README.md) · [Usage guide](../usage.md)

# Inkling 2 Mini

By default, [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini) loads the [Pi adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/tree/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c) even outside Pi. Pass `--adapter ''` for the base model or `--adapter DIR_OR_HUB_REPO` to merge a different attention LoRA.

## Common Invocations

```bash
uv run --locked mega-decode --reasoning-effort low generate 'What is 7 × 8?' --show-thinking
uv run --locked mega-decode --backend megakernel --loops 2 chat --max-len 4096
uv run --locked mega-decode --temperature 0 --no-parallel-prefill serve --verify-tokens 2 --max-len 8192
```

## Options & Behavior

- **Reasoning effort:** `--reasoning-effort` accepts `none`, `minimal`, `low`, `medium`, `high` (default), `xhigh`, `max`, or a number from `0` to `0.99`. `--show-thinking` displays reasoning in the terminal without changing generation or history; HTTP and Pi receive it separately.
- **DSpark verification widths:** The [DSpark drafter](../../src/mega_decode/inkling/draft.py) and [target](../../src/mega_decode/inkling/megakernel.py) support widths `2`, `4` (default), and `8`. Width `8` exceeds DGX Spark's shared memory. Set `--max-len` to a multiple of 64 for the megakernels.
- **Batched verification:** Each slot has its own history, but a block can round differently when verified alone. The attention output projection splits the sum over heads into halves for up to four total rows when a half fits, otherwise quarters. A BF16 rounding difference can survive in the convolution history and affect a later token, even if the current predictions agree.
- **Parallel prefill:** Speculative decoding uses [parallel prefill](../../src/mega_decode/inkling/prefill.py) for 512 or more new tokens. Pass `--no-parallel-prefill` to use verification blocks throughout. The two paths can round differently.
- **Local checkpoints & Varloop:** Local checkpoints default to no adapter and, outside Pi, a 40,960-token cache. Packed weights (`hf_quant_config.json`) use the megakernel, speculating when `mtp.safetensors` is present; unpacked weights use the PyTorch reference backend. For Varloop, `--loops N` sets a positive number of core passes — use target-only decoding (`--backend megakernel` for packed checkpoints; omit `--backend` for unpacked checkpoints) because DSpark expects features from fixed passes.

## Images

In [Pi or HTTP requests](../usage.md#images), Inkling pads the right and bottom edges to whole 40 × 40 pixel tiles. Each tile takes one ordinary sequence position. The tower's projected rows replace text embeddings **after** normalization. The server leaves 3 GiB for loading and running the tower on the first image.

## GB200 Fixture Replay

On GB200, replay the [Inkling fixtures](../../examples/inkling_decode_gb200.json) against the [unadapted checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) to check logits, cache contents, and greedy replies:

```bash
uv run --locked python examples/replay_inkling_decode.py /path/to/Inkling-2-Mini
```
