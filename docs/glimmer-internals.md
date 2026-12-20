[← Back to README](../README.md) · [Glimmer guide](models/glimmer.md)

# Inside a Glimmer Layer

Compare the row-major and packed BF16 target schedules on a B200-class GPU (SM100 or SM103 with 148+ SMs) using Warpdrive IKET traces. The [capture script](../examples/trace_glimmer_layer.py) runs both schedules on identical synthetic BF16 inputs — one sliding layer, 16 tokens, 63 cached positions — with no checkpoint required.

## Capturing Traces

Run the [inspector](../examples/inspect_glimmer_layer.py) from the repo root on an idle GPU, picking a fresh output directory for each capture (reserve the GPU first, e.g. prefix with `gpu-run --timeout 30 auto --` if available):

```bash
timeout -k 5s 20m uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --capture
```

Each IKET capture checks its output, cache, and scratch against its own unmarked run. For speed comparisons, use the unmarked graph timings (input restore plus layer), which alternate which schedule runs first each round: on a GB300 (SM103, 152 SMs) they are 207 µs for the row-major layer on 136 CTAs and 148 µs for the packed layer on 148 CTAs (median of six rounds' medians of 41 replays, from `python -m examples.trace_glimmer_layer --output-dir DIR --mode bench` at `1d4c532`). Waits overlap across warps and instrumentation changes timing, so do not sum waits as savings.

## Exploring `waits.html`

Open **`glimmer-traces/packed/waits.html`** locally:

- **Navigate:** Drag across time to zoom, use `W`/`S` to zoom and `A`/`D` to pan, or double-click to reset.
- **Inspect CTAs:** Click a CTA (thread block) to see its other warps, or add another CTA to compare on the same time axis. Try CTAs **37**, **80**, and **104** in both `row/` and `packed/`.
- **Colors:** Tiles and waits take the color of their owning phase even when a loader runs ahead of compute; gray means no matching phase.
- **Views:**
  - **Measured** shows warp 1 timestamps.
  - **Predicted** uses a [schedule model](../examples/glimmer_schedule.py) calibrated on earlier B200 captures (not the opened file) to estimate input readiness and BF16 tile-wave durations; it does not simulate individual loads or predict uninstrumented latency.
  - **Both** stacks the prediction above the measurement.
  - Hover for **Typical**, the median duration in this capture across CTAs sharing the same modeled assignment (owned projections and handoff prefetches).

## Output Artifacts

| File | What it shows |
| --- | --- |
| `roles.html` | Lighter capture without channel wait markers — inspect this first, since wait markers can shift time from gaps into `grid.sync` and perturb projection durations. |
| `pipeline.html` | Static warp roles and communication channels; select a role or channel to inspect its connections. |
| `phases.pftrace` | Both launches aligned at warp 1's first phase; counters count every CTA in a phase, even those skipping a tile. Look at `mlp.down`: row-major splits 208 tiles across 136 CTAs (72 do 2× work), whereas packed assigns one wider tile to 104 CTAs while CTAs 104–147 take gate/up work instead of Down. CTA 80 skips gate/up and enters Down early, so its Down marker includes waiting for activations. |
| `{row,packed}/roles.pftrace` | Nested phases and tiles. Row-major uses one weight loader and eight compute warps. Packed splits weight loads, activation loads, and tensor-core issue; warp 11 warms the instruction stream on selected CTAs; pairs of CTAs share activations and reuse each load across three gate/up pairs; selective handoffs (which can prefetch) replace full-grid barriers. |
| `{row,packed}/waits.pftrace` | Postprocessed with Attention Gym's Warpdrive tool for faded waits, channel counters, and inferred blocking arrows where available. Warp 0 is omitted from measured views because divergent polling can split its IKET records; gaps are not necessarily idle time. |

## The DFlash-2 Draft Layer

The traces above cover the target only. Each of the assistant's five denoising layers is also [one cooperative launch](models/glimmer.md#drafter-layers) over a 16-row noise block per history, and every schedule runs the same phases in order:

1. RMSNorm, then the projection of the [grouped convolution's](../src/mega_decode/glimmer/draft_conv.py) kernel deltas and the input convolution, which reads only the previous row of the same block.
2. Q, K and V projections, head norm and RoPE, and the append of the block's K and V to the assistant's cache.
3. Bidirectional grouped-query attention over the cached context and the block, then the O projection.
4. Output convolution, residual add and the FFN RMSNorm.
5. The second delta projection and input convolution, paired gate and up projections with SwiGLU, then down.
6. Output convolution and residual add.

Projections round to BF16 before each convolution, and a convolution rounds again before its residual add. The schedules differ in how a CTA takes its tiles:

| Schedule | Grid | Tiles and warps | Attention |
| --- | --- | --- | --- |
| [`DraftKernel`](../src/mega_decode/glimmer/draft_sm100.py): BF16, one history | 144 CTAs | 48-row weight tiles, so each projection fits in one wave. Twelve compute warps in three groups of four; warp 12 streams weights and warp 13 activations. | Under 512 keys, one CTA owns four query heads of one token. Longer blocks split each KV head's keys across 18 CTAs and one warp merges each row's split states. |
| [`BatchDraftKernel`](../src/mega_decode/glimmer/draft_sm100_tmem.py): BF16, one to four slots | 144 CTAs | One 64-row tile per CTA across every slot's 16 tokens, multiplied in tensor memory in K steps of 128; three gate/up pairs reuse each activation. Warp 8 loads weights, warp 9 activations, warp 10 issues MMAs and warps 0–7 drain tensor memory, normalize, convolve and attend. | Shared with the solo schedule; all slots split at the same 512-key threshold. |
| [`W4DraftKernel`](../src/mega_decode/glimmer/draft_sm100_quant.py): W4A16, one history or one to four slots | 144 CTAs | The tensor-memory schedule with the target's NVFP4 decode warps: the seven packed projections expand into BF16 tensor memory and take their FP32 weight scale before rounding, while the two convolution projections stay BF16. Activations are never quantized. | As above. |
| Portable [`LayerKernel`](../src/mega_decode/glimmer/layer.py) draft specialization: one history off B200-class GPUs | One CTA per SM, or 43 CTAs on Spark for the 30B W4A16 assistant | Eight compute warps and one weight loader, with grid barriers between phases | Each (token, KV head) task is split among the eight compute warps. |

On Spark the W4A16 draft visits queries for the same KV head together. The 43-CTA grid covers 128 attention tasks in three waves and 208 down-projection tiles in five. Each convolution thread updates eight adjacent BF16 columns. A CTA barrier publishes the residual before the FFN norm, whose threads read different columns.

At load time the [lossless binding](../src/mega_decode/glimmer/draft_packing.py) checks all seven scale planes and both convolution projections in every layer. If the scale bytes are 64–127 and the BF16 exponent fields 95–126, it packs them into 6 and 13 bits respectively. The FP4 codes stay in place. The five layers keep 289,402,880 extra bytes alongside the canonical weights. Their unique weight payload shrinks by 78,008,320 bytes, not necessarily the DRAM traffic: each convolution tile still requests four TMA boxes, the fourth shared with three neighbors. The kernel restores the original bits before multiplication. If any value is out of range or the side buffers cannot be allocated, the entire stack keeps the original storage with the same grid and convolution schedule.

The attention split is a device branch rather than a second kernel, because it pays off from 512 keys, far below the target's 4,096 ([shared notes](../src/mega_decode/megakernel/AGENTS.md#chat-and-speculation)).

## Rebuilding Views Offline

Omit `--capture` to regenerate HTML and Perfetto files without a GPU. Use repeated `--cta` flags for detailed Perfetto tracks and `--min-wait-ns` to filter short waits (default `128`). CTAs 136–147 only exist in the packed grid; if none of the selected CTAs exist in a grid, its detail files are omitted while HTML views keep all CTAs selectable:

```bash
uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --cta 71 --cta 72 --min-wait-ns 256
```
