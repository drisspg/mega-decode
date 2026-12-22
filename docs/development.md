[← Back to README](../README.md) · [AGENTS.md](../AGENTS.md)

# Development

## Architecture

- **[Runtime](../src/mega_decode/runtime.py):** Selects a model-specific decoder — [Inkling](../src/mega_decode/inkling), [Glimmer](../src/mega_decode/glimmer), or [Qwen4](../src/mega_decode/qwen4).
- **[Shared decoder](../src/mega_decode/megakernel):** Handles sampling, CUDA graph replay, and [HTTP streaming](../src/mega_decode/megakernel/serve.py). See [the shared package notes](../src/mega_decode/megakernel/AGENTS.md) for device and launch contracts.
- **Warpdrive:** Provided by the [pinned Attention Gym dependency](../pyproject.toml). See Warpdrive's [warp roles](https://github.com/meta-pytorch/attention-gym/blob/0aa11a00b6d3043de92421610665f8720c5a2e04/docs/warpdrive/roles.md) and [compile cache](https://github.com/meta-pytorch/attention-gym/blob/0aa11a00b6d3043de92421610665f8720c5a2e04/docs/warpdrive/cache.md) docs for how kernels overlap loads with compute and reuse compiled binaries.

To port a new model family, follow the [adding-megakernel-model skill](../.agents/skills/adding-megakernel-model/SKILL.md).

## Glimmer prefill dependency

`uv sync --locked` installs `flash-attn-4[cu13]==4.0.0b44`, the CuTeDSL package, on Linux aarch64 and x86-64. Do not install the classic `flash-attn` wheel. The explicit beta pin lets uv resolve this prerelease without opting unrelated dependencies into prereleases. FA4 requires `nvidia-cutlass-dsl>=4.6.2`; this repo pins CuTeDSL 4.8.1.

[Glimmer prefill](models/glimmer.md#prefill-attention) enables FA4's own persistent cache before importing it, under `fa4/` in the Warpdrive cache (`WARPDRIVE_CACHE_DIR`, otherwise `$XDG_CACHE_HOME/warpdrive` or `~/.cache/warpdrive`). These environment defaults are process-wide. Tests and `tools.verify` share that cache with the server. To override them set `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` or `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0` **before** importing `flash_attn.cute`. With caching off or an unwritable directory, a fresh process compiles again during model loading. FA4 kernels are not Warpdrive builds: `tools.verify ptx` covers the decoder, not the third-party attention kernels. Use the [GB300 replay](models/glimmer.md#prefill-replay-and-benchmark) for the numerical check. After an approved change to prefill rounding, commit the sources locally before recording a new fixture. Compare the changed planes and logits, fold the fixture into the same change, then replay it. Its `src_tree` must match `git rev-parse HEAD:src` when recorded; later source changes need only replay successfully.

## Local Verification

There is no hosted CI. Run checks locally from the repository root ([AGENTS.md](../AGENTS.md) lists all subcommands):

```bash
uv run --locked python -m tools.verify host                            # lockfile, ruff, and all CPU tests (GPUs hidden)
uv run --locked python -m tools.verify device --transformers-src DIR   # all GPU tests on one reserved SM100 GPU
```

- **Hardware:** Fused Qwen4 tests run on SM100, SM103 or GB10; some staged tests require SM100. Only skips for other hardware (GB10, a B200-class GPU with 148+ SMs, or a second GPU) are allowed under `device`.
- **`device` on a GB300 (SM103):** a full run cannot pass there, and the gate is not relaxed for it. Tests behind the `requires_sm100` fixture need compute capability 10.0 exactly, so each is reported as an error at setup with the reason `requires an SM100 GPU`: 90 tests at `3eda285`, 86 of them in Qwen4's files, 2 in `test_inkling_expert_stage.py` and one each in `test_glimmer_heads.py` and `test_glimmer_layer_attention.py`. The two expert-stage setup errors are the only remaining known Inkling failures on GB300. The run at `3eda285` did not supply `--transformers-src`, so `test_qwen4_mtp_head.py::test_checkpoint_forward_matches_sglang_fusion_and_hf_eager_decoder` skipped and the gate counted the skip as a failure. Supply the pinned Transformers source and investigate any actual parity failure. Compare failures with the baseline by cause, not just test name. The gate still exits 1, and the 90 tests remain unverified until an SM100 GPU runs them, which none has since the switch.
- **Slow GPU probe under `host`:** with GPUs hidden, CuTeDSL still asks the CUDA driver which architecture to compile for unless `CUTE_DSL_ARCH` names one. Where that call is slow (0.7 to 1.5 s each on a machine whose four GB300s were busy with other jobs), the tests that compile kernels offline pass the gate's two-minute limit and fail with `Timeout (0:02:00)!` and `node down`. Run `CUTE_DSL_ARCH=sm_100a uv run --locked python -m tools.verify host` there; the gate passes the variable to its tests. At `ee48f25` that run passed 1,818 tests in 130 s where the plain one timed out.
- **Test prerequisites:** Full `host` and `device` runs require each family's tokenizer and chat template in the local Hugging Face cache. Glimmer's tests also read, at the pinned 1.5 revisions, the NVFP4 target's `config.json` and `qat_quantization_spec.json` and, from both targets, `model.safetensors.index.json` and the weight shard that holds the token embedding; a full `device` run on a B200-class GPU reads the NVFP4 assistant as well, and looks for it in `~/.cache/huggingface/hub` even when the cache is elsewhere. Qwen4 Hugging Face parity tests require Transformers `src` at revision `cff9901b` (`--transformers-src`; optional for `host`, required for a full `device` run). CLI tests need neither, nor any weights.
- **Real-checkpoint smoke tests:** Run `uv run --locked python -m tools.verify real --model qwen4` (default), `--model inkling`, `--model glimmer` (BF16), `--model glimmer-nvfp4` (`--precision nvfp4`) or `--model glimmer-nvfp4-kv` (that checkpoint with `--kv-cache nvfp4`).

For model-specific fixture replays and benchmarks, see:
- [Inkling GB200 fixture replay](models/inkling.md#gb200-fixture-replay)
- [Glimmer GB300 prefill replay and benchmark](models/glimmer.md#prefill-replay-and-benchmark)
- [Glimmer step benchmark](models/glimmer.md#step-benchmark) and [layer trace inspector](glimmer-internals.md)
- [Qwen4 benchmarks & replay checks](models/qwen4.md#developer-cli-benchmarks--replay-checks)

## Compare Device Code

Run both commands from the checkout containing the tool, with the same locked environment. The first compiles `HEAD` (or another trusted revision); the second compiles the working tree, including uncommitted changes. No GPU, model download or checkout switch is needed.

```bash
uv run --locked python -m tools.verify ptx agent_space/before.json --revision HEAD
uv run --locked python -m tools.verify ptx agent_space/after.json --compare agent_space/before.json
```

Each manifest maps `architecture/family/specialization` to SHA-256 of the raw PTX, including any trailing NULs. The comparison prints counts, names changed, added and removed kernels, and exits 1 on any difference. Use the same `--family`, `--arch` or `--no-triton` filters on both sides for a narrower check. `--workers` bounds parallel CPU compiles. Keep generated files outside version control.

By default the tool compiles for `sm_100a` (152 SMs) and `sm_121a` (GB10). Pass `--arch sm_103a` to compile the same datacenter matrix as SM100 for SM103 (GB300, modelled with 148 SMs; real parts can report 152) instead. This checks compiler output, not execution: Glimmer 1.5 [ran on GB300 and, with NVFP4, on GB10](models/glimmer.md#hardware-coverage). Only `sm_100a` remains untested on hardware.

For a new model, add its production calls to the [matrix](../tools/verify/ptx_cases.py) and its name to [`ptx.Family`](../tools/verify/ptx.py). The host tests check that the matrix covers every CLI model, that serializing the batch preserves its disk keys, and that the launcher finds a fresh worker’s Qwen4 row kernels. If a kernel needs strict alias checking, pass `**STRICT_CHECKS` from [`megakernel.constants`](../src/mega_decode/megakernel/constants.py) so both checks travel together to the worker.

The matrix runs the backends' `kernels()` inventories on synthetic weights. It retains production widths because the HF parity fixtures' small head dimensions cannot run these kernels. Entries are distinct compiles, not launches: runtime-only grids and token counts share a hash. The current tool and fixtures drive both snapshots, so the selected revision must have compatible host APIs.

- **Inkling:** one token and verification widths 2, 4 and 8 (8 exceeds GB10 shared memory), sliding/full and message variants, dequantized and packed NVFP4/MXFP8, portable and SM100 native experts, both head precisions, DSpark (including the paired backbone and the 132-, 148- and 152-SM draft head specializations on SM100) and parallel prefill. Independent visits cover two to four sequences with two-token verification, plus four-token verification for two sequences.
- **Qwen4:** BF16 and FP8 halves, staged components, visits, MTP and T=2..4 block kernels with both private and leased epochs. On GB10 the staged components and BF16 visits are individual compile probes, not admitted runner schedules; streamed FP8 visits are SM100 only. Leased blocks also cover 2–4 independent histories with one or two rows each.
- **Glimmer:** [prefill rows](../src/mega_decode/glimmer/prefill_rows.py) and [appends](../src/mega_decode/glimmer/prefill_kv.py) on both architectures: centered and paired norms, Q/K, gates, uncentered input and draft context norms, BF16 and NVFP4 embedding, BF16 target and draft appends and the fused NVFP4 append with prefix materialization. The matrix also covers GB10's fused SwiGLU quantizer, T=1..16, portable target (with split keys at T=16 on GB10, for each recipe) and DFlash-2, plus SM100's twelve BF16 prefill GEMMs (five packed, seven row-major), seven BF16-product and two native W4A4 NVFP4 prefill GEMMs and their activation quantizers, three attention-input groups (plain BF16, packed BF16 and W4A16) and three paired SwiGLU groups (plain BF16, packed BF16 and native W4A4), 148/136-CTA packed target and mixed recipes with and without split keys, the fixed-grid draft layers ([BF16 solo](../src/mega_decode/glimmer/draft_sm100.py), [BF16 for one to four slots](../src/mega_decode/glimmer/draft_sm100_tmem.py) and [W4A16](../src/mega_decode/glimmer/draft_sm100_quant.py)) and context projection, both [draft selectors](../src/mega_decode/glimmer/draft_selector.py), and 148/152-CTA vocabulary logits, argmax and top-16. Targets whose full-attention layers read an NVFP4 KV cache add `_kvnvfp4` names beside the BF16 ones. `GLIMMER_RECIPES` lists Meta's Glimmer 1.5 NVFP4 recipe, then earlier mixed-precision and test recipes, not every possible custom packing. The batch cases cover portable target and DFlash-2 MMA group counts through the portable row limit (64 rows on Spark, one per SM on larger devices), plus the Warpdrive commit kernels of both assistants: the context projection for every slot count and the K/V commit for every block width.

For Glimmer's [batched verification](models/glimmer.md#batched-verification), the batch axis is a compile-time count of 16-row blocks on the fixed schedule. The matrix includes the 148- and 136-CTA grids at each count from one to four, with and without `_full`, for packed BF16 and Meta NVFP4. Only the Meta recipe adds `_kvnvfp4`: chat requires NVFP4 weights for that cache, and sliding layers always store BF16. The target vocabulary pass uses `_n32` for two slots and `_n64` for three or four; a single slot uses the solo head.

Each architecture gets a fresh process with `CUTE_DSL_ARCH` set before import, `CUTE_DSL_NO_CACHE=1` and private temporary storage. The worker supplies target device properties, calls each `jit_cache` function's `__wrapped__` directly and uses Warpdrive's `capture_ptx` instead of `CUTE_DSL_KEEP_PTX` (long mangled dump filenames can exceed filesystem limits). Only `checked=False` builds are compared: bounds checks embed source locations. Each specialization gets a private dump even when CuTeDSL produces the same filename.

The [handwritten Triton probes](../tools/verify/ptx_triton.py) intercept launches before driver access, then call `triton.compile` on `ASTSource` with an explicit CUDA `GPUTarget`, a fresh cache, `TRITON_ALWAYS_COMPILE=1` and `TRITON_DISABLE_LINE_INFO=1`. The suffix on each Triton name identifies its bound signature, constants, argument attributes and launch options. These probes include Qwen4 MTP input fusion, argmax and KV repair, and Glimmer's RMSNorm, softcap, unpacking, NVFP4 embedding, W4A16 and W4A4 projections, and the PyTorch-path DFlash-2 denoiser and selector. Glimmer's commit is a Warpdrive kernel in the main matrix.

Both paths check the emitted `.target` before hashing. A match proves equality only for the listed PTX, not Inductor-generated kernels, post-link prefetch patches, SASS, numerical results or runtime behavior.

The historical [Qwen4 FP8](../examples/qwen4_fp8_ptx.json) record compares uncached host-wrapper builds and also reports cubin extraction, disassembly and lint results. The [sampling](../examples/qwen4_sampling_ptx.json) record compares BF16/FP8 T=1..4 inventories and separately compiles MTP Triton launches from their bound signatures. Keep those records as evidence for their revisions. `ptx --family qwen4` covers both PTX matrices, including the full and 98,304-token draft vocabularies, not their additional analyses.

## Loading checkpoints on DGX Spark

On GB10, the [shared checkpoint reader](../src/mega_decode/megakernel/checkpoint.py)
reads the original shards in file order through bounded pinned buffers. It uses direct
I/O where available and buffered reads otherwise. Copies are ordered on the caller's
stream. No conversion step or second checkpoint is needed. Inkling and Glimmer use
load_safetensors_cuda with a key selector. Qwen4 passes contiguous destination views
to the same reader for expert rows and PLE shards.

## Reusing Decoder Primitives

Choose the smallest device operation that matches the checkpoint. These CuTeDSL helpers run inside the caller's kernel, not as separate launches.

| Operation | Shared primitive | Example |
| --- | --- | --- |
| Dense BF16 projection | [`multi_gemv.dense_tile`](../src/mega_decode/megakernel/multi_gemv.py) consumes [`ring.load_boxes`](../src/mega_decode/megakernel/ring.py) stages, with optional paired gate/up weights | [Portable Glimmer target and DFlash](../src/mega_decode/glimmer/layer.py) |
| Warp RMSNorm | [`regmath.warp_inv_rms`](../src/mega_decode/megakernel/regmath.py) takes FP32 fragments of one row across a full warp. Use `warp_inv_rms_from_squares` when each lane accumulates FP32 squares as it loads. Apply the model's weights and rounding separately. | [DSpark](../src/mega_decode/inkling/draft_ctx_kernel.py), [Qwen4 GDN](../src/mega_decode/qwen4/gdn_kernel.py) and [Glimmer Q/K](../src/mega_decode/glimmer/layer_attention.py) |
| BF16 sigmoid gate | [`regmath.sigmoid_gate_bf16`](../src/mega_decode/megakernel/regmath.py) rounds both the value and sigmoid before their product. Don't use it for an FP32 sigmoid. | [Qwen4 indexed attention](../src/mega_decode/qwen4/indexed_half.py) and [Glimmer](../src/mega_decode/glimmer/layer_attention.py) |
| Uncapped BF16 SwiGLU | [`regmath.swiglu`](../src/mega_decode/megakernel/regmath.py) rounds both inputs, SiLU, and the product separately | [Qwen4 experts](../src/mega_decode/qwen4/moe_kernel.py) and Glimmer |
| BF16 dot products with custom layouts | [`multi_gemv.mma_unit`](../src/mega_decode/megakernel/multi_gemv.py) takes two rows of packed A words and one of B | [Inkling draft QK](../src/mega_decode/inkling/draft_backbone_kernel.py) and [Qwen4 indexed attention](../src/mega_decode/qwen4/indexed_half.py) |
| Transposed PV | [`multi_gemv.pv_words`](../src/mega_decode/megakernel/multi_gemv.py) packs V as the A operand of VᵀPᵀ. The caller supplies only visible or safely padded values. | [Qwen4's selected rows](../src/mega_decode/qwen4/indexed_half.py) and [Glimmer's online softmax](../src/mega_decode/glimmer/layer_attention.py) |
| Split attention | [`attention.split_span`, `split_blocks` and `split_of_block`](../src/mega_decode/megakernel/attention.py) assign keys to splits (Glimmer's `layer_attention.split_keys` assigns whole tiles); `merge_partials` (or `split_scales` for warp-distributed statistics, `lane_scales` for a runtime split count) merges log2 softmax states, with the finite `EMPTY_MAX` for an empty split | [Inkling attention merge](../src/mega_decode/inkling/attn_half.py), [Glimmer layer attention](../src/mega_decode/glimmer/layer_attention.py) and [Glimmer B200 draft](../src/mega_decode/glimmer/draft_sm100.py) |
| FlashAttention tile step (warp MMA) | [`flash_tile.stage_rows`, `tile_scores`, `softmax_row` and `tile_accumulate`](../src/mega_decode/megakernel/flash_tile.py) stage swizzled K/V tiles and fold them into log2 softmax states (`fetch_rows` and `store_rows` stage tiles through registers instead of cp.async, and `ring_tiles` addresses K/V tile pairs in a ring); the caller owns the mask, scale, sink and output rounding | [Inkling prefill attention](../src/mega_decode/inkling/prefill_attn_kernel.py), [Glimmer split-KV attention](../src/mega_decode/glimmer/layer_attention.py) and [Glimmer B200 draft](../src/mega_decode/glimmer/draft_sm100.py) |
| NVFP4 K/V rows | [`kv_quant.nvfp4_kv_block`](../src/mega_decode/megakernel/kv_quant.py) quantizes a head's 16-channel blocks as a row is appended and `store_nvfp4_block` writes them; `nvfp4_kv_frag8` and `nvfp4_kv_words16` decode a row in registers in place of `regmath.load_words16`; `fetch_nvfp4_rows` and `store_dequant_rows` stage decoded rows into `flash_tile` tiles (`flash_tile.tile_chunk` gives each thread's row and chunk). Every rounding is one explicit `.rn` instruction, bit-exact with the host oracle in [`kv_cache`](../src/mega_decode/megakernel/kv_cache.py). | [Glimmer layer attention](../src/mega_decode/glimmer/layer_attention.py) |
| Rotate-half RoPE | [`rope.hf_bf16_angle` and `hf_bf16_rotate`](../src/mega_decode/megakernel/rope.py) for the HF bf16 rounding, `fp32_rotate` for single rounding | [Glimmer](../src/mega_decode/glimmer/layer_attention.py), [Qwen4 indexer](../src/mega_decode/qwen4/indexer_kernel.py) and [DSpark](../src/mega_decode/inkling/draft_ctx_kernel.py) |
| Packed FP8/FP4 weights | [`quant_gemv`](../src/mega_decode/megakernel/quant_gemv.py) decodes E4M3/E2M1 codes and scales to BF16 (`nvfp4_bf16x8`, `mxfp8_bf16x8`, `e4m3x4_bf16x4`) | [Qwen4 block FP8](../src/mega_decode/qwen4/block_fp8.py) and [Glimmer W4](../src/mega_decode/glimmer/layer_quant.py) |
| NVFP4/MXFP8 prefill and decode | [`quant_gemv.decode_weight_chunk`](../src/mega_decode/megakernel/quant_gemv.py) selects the row's scale byte. [`act_quant.quantize_chunk_with_scales`](../src/mega_decode/megakernel/act_quant.py) quantizes eight activations per lane. Zero-fill tail lanes before the shuffles and predicate only the store. | Inkling [weight gather](../src/mega_decode/inkling/prefill_weight_kernel.py), [activation prefill](../src/mega_decode/inkling/prefill_act_quant_kernel.py) and [MLP](../src/mega_decode/inkling/mlp_half.py) |
| Row-streamed BF16 GEMV | [`ring.WeightRingPlan`](../src/mega_decode/megakernel/ring.py) owns the stage layout; `load_rows` feeds `gemv.gemv_tile` for unboxed rings and `multi_gemv.gemv_bf16` for boxed rings | [Qwen4 head](../src/mega_decode/qwen4/head_kernel.py) and [Inkling matrix rows](../src/mega_decode/inkling/common.py) |

On the host, [`formats`](../src/mega_decode/megakernel/formats.py) names the weight and KV storage formats without importing CuTeDSL, [`kv_cache`](../src/mega_decode/megakernel/kv_cache.py) holds a cache whose layers differ in format or capacity (`LayeredKV`, `KVGroup`, `NVFP4Planes`) with the PyTorch oracle of NVFP4 storage, and [`paging.kv_alloc`](../src/mega_decode/megakernel/paging.py) allocates each plane with its dtype, so the page pools grow, park and move uint8 code and E4M3 scale planes like BF16 rows.

Keep the schedule, masking, cache updates, and model-specific math inside the family. For example, Inkling softcaps its gate and up projections, so it cannot substitute the uncapped SwiGLU. See [the shared package notes](../src/mega_decode/megakernel/AGENTS.md) for launch epochs, cache keys, and the speculative driver.
