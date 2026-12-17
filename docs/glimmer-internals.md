[← Back to README](../README.md) · [Glimmer guide](models/glimmer.md)

# Inside a Glimmer Layer

Compare the row-major and packed BF16 target schedules on a B200-class GPU (SM100 or SM103 with 148+ SMs) using Warpdrive IKET traces. The [capture script](../examples/trace_glimmer_layer.py) runs both schedules on identical synthetic BF16 inputs — one sliding layer, 16 tokens, 63 cached positions — with no checkpoint required.

## Capturing Traces

Run the [inspector](../examples/inspect_glimmer_layer.py) from the repo root on an idle GPU, picking a fresh output directory for each capture (reserve the GPU first, e.g. prefix with `gpu-run --timeout 30 auto --` if available):

```bash
timeout -k 5s 20m uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --capture
```

Each IKET capture checks its output, cache, and scratch against its own unmarked run. For speed comparisons, use the unmarked graph timings (input restore plus layer), which alternate which schedule runs first each round. Waits overlap across warps and instrumentation changes timing, so do not sum waits as savings.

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

## Rebuilding Views Offline

Omit `--capture` to regenerate HTML and Perfetto files without a GPU. Use repeated `--cta` flags for detailed Perfetto tracks and `--min-wait-ns` to filter short waits (default `128`). CTAs 136–147 only exist in the packed grid; if none of the selected CTAs exist in a grid, its detail files are omitted while HTML views keep all CTAs selectable:

```bash
uv run --locked python -m examples.inspect_glimmer_layer glimmer-traces --cta 71 --cta 72 --min-wait-ns 256
```
