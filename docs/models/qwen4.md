[← Back to README](../../README.md) · [Usage guide](../usage.md)

# Qwen4-35B-A3B

The default [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) is a 60 GB download. For the [BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) (about 106 GB), pass `--precision bf16` on SM100 or SM103. Omit `--precision` when loading a local snapshot with `--checkpoint`.

## Common Invocations

```bash
uv run --locked mega-decode --model qwen4 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 --precision bf16 generate 'Explain speculative decoding in two sentences.'
uv run --locked mega-decode --model qwen4 --backend megakernel generate 'Explain a CUDA graph.'
uv run --locked mega-decode --model qwen4 pi --no-tools 'What is the capital of France?'
uv run --locked mega-decode --model qwen4 --backend dflash2 generate --verify-tokens 4 'Write a merge sort in Python.'
uv run --locked mega-decode --model qwen4 serve
```

## Options & Behavior

- **Sampling:** Both Hub checkpoints default to temperature `1.0`, top-k `20`, and top-p `0.95`. Local checkpoints read `generation_config.json` and fall back to greedy if the file is missing or sampling is off. Sampling can help avoid [repetitive greedy replies](../../examples/reproduce_qwen4_greedy_loop.py).
- **Thinking mode:** Pass `--thinking` after the command to enable reasoning. Pi starts at `high`; pass `pi --no-thinking` to disable it.
- **Backend selection:** On DGX Spark and B200-class GPUs (SM100 or SM103 with at least 148 SMs), the built-in FP8 checkpoint uses DFlash-2 for `generate`, `chat`, and serial `serve`, and on Spark for Pi with explicit `--sessions`. Other Pi launches, local snapshots, draft shortlists and other GPUs keep MTP. Use `--backend megakernel-spec` to choose MTP without downloading the separate assistant. [Fixed batches](../usage.md#streaming-http-server) default to target-only decode.
- **MTP verification & cache:** The checkpoint's [multi-token predictor](../../src/mega_decode/qwen4/mtp_kernel.py) supports verification widths `2`, `3` (default), and `4`. Cache capacity must be a multiple of 4 because the attention index groups tokens in fours.
- **DFlash-2:** `--backend dflash2` loads the [pinned RadixArk assistant](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) instead of MTP. It proposes a single chain using a 2,048-token sliding window. Verification includes the anchor: widths `2`, `3` and `4` (default) use one target pass. `--verify-tokens 8` also uses one pass on B200-class GPUs (SM100 or SM103 with at least 148 SMs), and two four-row passes elsewhere. At positive temperature, the verifier samples from the filtered target and accepts matching proposals. Single-request decode only; no `--batch-size` or `--draft-vocab`. Where it is the default, an assistant that is neither cached nor downloadable falls back to MTP (widths `2` to `4`) with a warning.
- **DFlash-2 speed:** On GB300 (sm_103a, 152 SMs), one FP8 request, DFlash-2 at width 4 against MTP at width 3, decode tokens/s. Eight short prompts at the checkpoint's sampling defaults: 682 against 611 without thinking and 661 against 587 with it. Four source-code prompts at the same defaults: 590 against 592 after 8,000 tokens and 555 against 561 after 32,000. Greedy, with thinking, 24 prompts each: HumanEval 859 against 737, GSM8K 906 against 757, MT-Bench 654 against 622. Width 8 reaches 921 and 1,047 on the first two, but only 560 on MT-Bench. Prefill is no slower. Pi keeps MTP: on 25 recorded Pi turns of 7,000 to 71,000 tokens, with thinking and the default sampling, MTP decodes 567 tokens/s and DFlash-2 540. MTP at width 4 reaches 585 there, but is about 5% slower than width 3 on short prompts.
- **DFlash-2 kernels:** On B200-class GPUs one launch [denoises the draft block](../../src/mega_decode/qwen4/dflash_kernel.py) through all five assistant layers and another commits up to eight verified tokens. The BF16 LM head stays a dense projection, whose logits a top-16 launch and the selector shared with Glimmer turn into drafts. Other GPUs, and prefill chunks longer than eight tokens everywhere, use the assistant's PyTorch path; both store the same context, so a session can mix them.
- **DGX Spark:** Pass `--backend spark` to select single-token PyTorch decode instead of Warpdrive.
- **Mixed GPUs:** Decode kernels target the selected GPU. Until Attention Gym accepts a compile target for its GDN prefill kernels, Qwen4 also requires CuTeDSL's default to match that GPU. If it differs, set `CUTE_DSL_ARCH` to `sm_100a`, `sm_103a` or `sm_121a` for the selected GPU before starting the process.

## Images

In [Pi or HTTP requests](../usage.md#images), each image uses a grid of 32 × 32 pixel tiles. Each tile occupies one cache row, but the next text position advances by the longer grid dimension, not by the area. The server preserves that offset when resuming a conversation and leaves 5 GiB for the vision tower and its scratch space.

## Why Prompt Length Can Affect Results

For short turns, the [chat driver](../../src/mega_decode/qwen4/chat.py) can replay known tokens through the decode kernels without drafting or sampling. Longer prompts, or blocks that can't be padded within the cache, use [batched prefill](../../src/mega_decode/qwen4/prefill.py).

On DGX Spark, the [gate and up projection](../../src/mega_decode/qwen4/prefill_moe.py) reads routed rows directly from the input instead of copying each token eight times. The fused activation still rounds SiLU to BF16 before multiplying by the up projection. The 4,096-token cutoff for taller FP8 tiles is a heuristic: with eight routes per token, that gives an average of 128 rows per expert.

On GB10, the driver replays at most **two blocks**. With a 3,072-token cached prefix, single-token replay beat batched prefill at two tokens (52 vs. 62 ms) but lost at three (77 vs. 63 ms). With the three-token MTP verifier, replay won at six tokens (67 vs. 74 ms) but lost at seven (98 vs. 75 ms). These are medians of five warm runs on the pinned FP8 checkpoint, not universal cutoffs.

To reproduce, set `CHECKPOINT` to the local FP8 snapshot directory and run from the repository root on GB10:

```bash
for backend in megakernel megakernel-spec; do
    uv run --locked python examples/bench_qwen4_resume.py "$CHECKPOINT" src/mega_decode/qwen4/ref.py "resume-$backend.json" --backend "$backend"
done
```

With FP8 weights, batched prefill and Spark decode use BF16 activations for routed experts, while SM100 and SM103 decode quantize those inputs to FP8 as well — so the two prefill paths can produce different logits from the same checkpoint.

## Optional Draft Vocabulary

The MTP drafter scores the full vocabulary by default. A [shortlist for English and code](../../examples/draft_vocab/ids_comb-96.json) reduces draft work, though it may lower acceptance on other text. Only the drafter is restricted; the target still scores the full vocabulary before filtering.

```bash
uv run --locked mega-decode --model qwen4 --draft-vocab examples/draft_vocab/ids_comb-96.json generate 'Write a Python binary search.'
```

To [build your own shortlist](../../examples/draft_vocab/choose_vocab.py) on CPU, count Qwen4 token IDs separately for target completions (without prompts) and an independent corpus, saving each histogram as `{"token_ids":[10,42],"counts":[3,1]}`:

```bash
uv run --locked python examples/draft_vocab/choose_vocab.py --target completions.json --corpus corpus.json --size 98304 my-ids.json
```

## Developer CLI, Benchmarks & Replay Checks

The developer CLI exposes additional backends and `--revision` (omit `--prompt` for interactive use), and the benchmark module measures one fixed-position decode step on SM100:

```bash
uv run --locked python -m mega_decode.qwen4.chat --help
uv run --locked python -m mega_decode.qwen4.bench --schedule megakernel --json-out qwen4.json
```

For the [Qwen4 examples](../../examples), replace `/path/to/snapshot` with your local BF16 checkpoint directory. The [long-prompt](../../examples/bench_qwen4_prefill.py) and [short-turn](../../examples/bench_qwen4_resume.py) benchmarks share the same corpus and allocate a 524,288-token cache (pass `--backend megakernel` to `bench_qwen4_resume.py` for single-token replay):

```bash
curl -fL 'https://raw.githubusercontent.com/GITenberg/Moby-Dick--Or-the-Whale_2701/bdf1948e6cd00963730971e5624e764a35f238c3/2701-0.txt' -o 2701-0.txt
uv run --locked python examples/bench_qwen4_prefill.py /path/to/snapshot 2701-0.txt qwen4-prefill.json --validate
uv run --locked python examples/bench_qwen4_resume.py /path/to/snapshot 2701-0.txt qwen4-resume.json --backend megakernel-spec
```

Check [greedy trajectories](../../examples/qwen4_trajectories.json), time [decode](../../examples/bench_qwen4_decode.py) and [sampling](../../examples/bench_qwen4_sampling.py), or [verify the sampler](../../examples/check_qwen4_sampling.py):

```bash
uv run --locked python examples/bench_qwen4_decode.py /path/to/snapshot --json-out qwen4-decode.json
uv run --locked python examples/bench_qwen4_sampling.py /path/to/snapshot --json-out qwen4-sampling.json
uv run --locked python examples/check_qwen4_sampling.py confirm /path/to/snapshot --json-out confirmation.json
uv run --locked python examples/check_qwen4_sampling.py replay /path/to/snapshot --json-out replay.json
uv run --locked python examples/check_qwen4_sampling.py seeds /path/to/snapshot --json-out seed-cohorts.json
```
