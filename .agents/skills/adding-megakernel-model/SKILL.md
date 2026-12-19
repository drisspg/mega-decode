---
name: adding-megakernel-model
description: Adds a model family to mega-decode, from a PyTorch oracle and persistent decode kernels to chat and serving. Use when porting a model or extracting decoder code shared by multiple families.
---

# Adding a megakernel model

Start with the [shared decoder contracts](../../../src/mega_decode/megakernel/AGENTS.md).
A family lives under `src/mega_decode/<family>/`: it owns its checkpoint loader, numerics, cache,
instruction tables and launches. Import shared decoder code from `mega_decode.megakernel` and
Warpdrive from the Attention Gym revision pinned in `pyproject.toml` and `uv.lock`. Do not import
Attention Gym examples or kernels from a sibling model. [Inkling](../../../src/mega_decode/inkling)
is the example for quantized experts and a DSpark drafter; [Qwen4](../../../src/mega_decode/qwen4)
is the example for a hybrid Gated DeltaNet / indexed-attention model with MTP. See
[Glimmer](../../../src/mega_decode/glimmer/layer.py) for a cooperative layer shared by a
dense target and its DFlash-2 assistant, a ModelOpt W4A4 recipe and an NVFP4 KV cache.

## Agree on the execution boundary

Before splitting work, identify what runs together in a persistent launch for decode,
verification and drafting. Carry the agreed boundaries into delegated tasks. If “megakernel”
could mean materially different schedules and the request and repo don't settle it, ask
before choosing. Ask before relaxing an agreed boundary, too.

When delegating a fused layer, split work at device-function boundaries. Agree on tensor layouts,
which warps participate, who owns scratch and where writes become visible. The layer owner
assembles the schedule and checks it end to end. Standalone launches can test the pieces
without becoming the production path.

The oracle and a capturable baseline are useful milestones. A CUDA graph can replay thousands
of separate kernels, so neither graph capture nor matching logits establishes fusion. Before
calling a path complete, check a warmed production trace against the intended launches. Report
any remaining separate operations and distinguish unfinished paths from the ones verified.

## Establish one-token decode

1. **Geometry and oracle.** Check the actual checkpoint's head dimensions, projection tile sizes,
   dtypes, cache layout and target GPU against the primitives it uses. Reject unsupported shapes
   before launch. Write a PyTorch `ref.py` with the model's rounding boundaries and compare it
   against the upstream eager model on tiny weights and short real prompts. State which results
   match bitwise and which deliberately differ (for example, activation quantization).
2. **Capturable baseline.** Keep token, position and mutable state on device; allocate caches
   and outputs before capture. Verify a second replay with changed inputs against the oracle.
3. **Kernel and schedule.** Start with one layer's producers and consumers; compare each launch
   on the same inputs before comparing full-step logits. For cross-CTA polls, establish both
   co-residency and dependency order; reserve epochs across replays and rewinds. Exercise cache
   tails filled with NaNs, positions at block boundaries and repeated steps. Cover each shipped
   specialization and show that runtime-size changes reuse the compile via `cache_info()`.
   Read SM count, shared memory and the compile target from `megakernel.device.hardware`, and
   reuse the device helpers in the development guide's
   [primitive table](../../../docs/development.md#reusing-decoder-primitives) before writing your own.
4. **Quantized experts, when applicable.** Read the checkpoint's quantization config, including
   activation scaling and where routing weights enter. Use `megakernel.formats` and `inkling/quant.py`
   as packing references. Check codes, scales and dequantized block values bitwise. Compare a
   kernel that decodes into BF16 blocks with its BF16 implementation on those exact blocks;
   a native block-scaled MMA can round differently. State and test its own error budget instead.
5. **Quantized KV cache, when applicable.** Validate the checkpoint's declaration strictly before
   honoring the option, as Glimmer's `modelopt.kv_cache_spec` does, and keep BF16 the default
   until a long-context quality comparison passes. Build the cache as a `megakernel.kv_cache.LayeredKV`
   and reuse `kv_quant` and `paging.kv_alloc` ([KV cache storage](../../../src/mega_decode/megakernel/AGENTS.md#kv-cache-storage)).
   Compare attention over the quantized planes bitwise with the BF16 kernel on the decoded cache,
   show that the BF16 kernels' PTX did not change, and report bytes per slot, step time at short
   and long contexts and a teacher-forced quality comparison against the BF16 cache.

## Integrate the family

- Implement the `ChatModel` and `DecodeBackend` protocols in
  [`megakernel/chat.py`](../../../src/mega_decode/megakernel/chat.py). The chat model takes a
  required keyword `device` from `load_chat` and reports it as `ChatModel.device`; everything
  else allocates on it or on a tensor's device (`tests/test_cuda_device.py`). `kernels()` lists the
  actual `jit_cache` calls the backend precompiles; check the list with the `record_compiles`
  fixture. It must name every kernel a request can launch, and warm-up must reach each prefill
  and decode shape class, so that no request compiles: count compiles after startup, as
  `tests/test_glimmer_warmup.py` does. Test prompt suffix reuse and a changed prefix against a
  fresh chat.
- For a drafter, implement `DraftModel` and `TargetBlock` from `megakernel/spec.py` and expose
  `SpecStep` through `megakernel.chat.SpecBackend`. Compare eager and graph-replayed commits to
  `spec.greedy_host_loop` over the **same block verifier**: greedy block logits need not round
  like one-token logits. Test rejection/rewind for every stateful cache, causal masking of future
  rows and the default and boundary verify widths. Positive-temperature rejection sampling also
  needs the conditional distribution used to draw each proposal; otherwise reject positive
  temperatures.
- The public `mega-decode` CLI selects a `Profile` in [`runtime.py`](../../../src/mega_decode/runtime.py),
  not in the shared chat's `FAMILIES` registry. Wire the public model choice, validated options
  and family chat/server there. Pin each Hub repo the family downloads in its `ref.REVISIONS`,
  which its `ref.checkpoint_dir` reads, as Inkling does, so the developer loaders get the pin
  too. `FAMILIES` is only for model-type dispatch in the developer chat CLI. Add a provider to
  `src/mega_decode/models.json` if exposing Pi. Test `generate`, the loopback server (including
  disconnect and resumed turns) and Pi's no-tools path.

## Validation and shared changes

From the repository root run `uv sync --locked` in this checkout's own environment. Reserve one
supported GPU and apply a process timeout to GPU commands, for example:

```bash
gpu-run --timeout 3600 auto -- timeout --kill-after=5s 600s \
  uv run --locked mega-decode --model qwen4 --checkpoint /path/to/snapshot generate 'What is the capital of France?'
```

Use the new family's model name and pinned checkpoint for its real smoke, and add the family to
`tools/verify/real.py` so that `real` scripts its conversation. Tests on tiny weights do not
replace a real prompt; see the [development guide](../../../docs/development.md) for current hardware,
checkpoint and Transformers requirements.

Use `megakernel.bench_support` for warm fixed-position graph replays in both AB and BA
order on the same device. Compare **ms per step** at short and long contexts with the same
anchor and prefilled prefix. Include a context beyond the sliding window when applicable.
Synthetic KV isolates scaling but cannot validate acceptance. Attribute device time by phase
before optimizing launch counts.

For **ms per committed token**, time generation separately from prefill. Compare complete
turns on the same prompts, sampling settings and verify width: copying a prompt can inflate
short-prefix acceptance. Report tokens per verification step, whether that includes the
bonus token, and whether you pooled steps or averaged per request.

Extract code to `megakernel/` only when it has a current user and no family semantics. Update
importers, not compatibility aliases. Extend [the import-boundary test](../../../tests/test_megakernel_package.py)
for a new family and [the compile-key test](../../../tests/test_megakernel_cache.py) for any new
source dependency. For a device-code move, compare [`tools.verify ptx`](../../../docs/development.md#compare-device-code)
manifests before and after, and add the family's specializations to its
[matrix](../../../tools/verify/ptx_cases.py); for a runner change, replay each affected family on
supported hardware. Document the family's
invocation and limits in `README.md` and `docs/models/`, and new shared contracts in the package notes.

Run the [verify commands](../../../AGENTS.md#verify) that apply to the change.

A row of [the feature map](../../../tools/verify/features.py) that names no family lists tests of
every family's code: add one that exercises the new family's own code for its feature and fails
when it breaks, or a comment over the row naming the gap.
