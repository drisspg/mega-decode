# mega-decode

Decode megakernels for Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B (`src/mega_decode/{inkling,qwen4,glimmer}`), their [shared driver and its contracts](src/mega_decode/megakernel/AGENTS.md), and the `mega-decode` CLI, HTTP server and Pi launcher. To port a model, follow the [adding-megakernel-model skill](.agents/skills/adding-megakernel-model/SKILL.md).

## Choosing a decode path

- Start with the command a user actually runs, without tuning flags. Check the resolved checkpoint, backend, sampling policy and verify width. Exercise the checkpoint's sampling defaults as well as greedy decode; a temperature-zero run alone doesn't justify a new default.
- Preserve Pi's automatic transition from one request to overlapping agents. Test the return to solo decode and prefix reuse after an edit. Don't require the user to predict concurrency or special-case subagent prompts.
- Extend the family's Warpdrive kernels rather than replacing them with a PyTorch loop. For fusion work, inspect a replay trace: one CUDA graph is not one kernel. Keep family-specific scheduling with the model and share mechanisms that already have multiple callers.
- Compare warm generation on the same prompts and hardware. Separate prefill from decode and per-request from aggregate throughput. Report the actual precision, sampling settings and concurrency. Keep run-by-run numbers and traces out of the README; use it for commands and supported behavior.

## Verify

There is no hosted CI: these commands are the CI, run locally from the repository root (prefix each with `uv run --locked python -m tools.verify`).

| Command | Checks | Run |
|---|---|---|
| `host [--transformers-src DIR]` | lockfile, ruff and every CPU test, GPUs hidden (a few minutes; `host --help` lists what it needs, and `CUTE_DSL_ARCH=sm_100a` in front [avoids a slow GPU probe](docs/development.md#local-verification)); given DIR, the Hugging Face parity tests must run rather than skip | before every commit |
| `device [TESTS]` | tests on one reserved SM100 GPU, where any skip fails but one for other hardware: GB10, a B200-class GPU (148+ SMs) or a second GPU (`device --help` lists what a full run needs). On a GB300 the tests that need SM100 exactly error, so a full run fails: [how to read it](docs/development.md#local-verification) | after changing code that a GPU test reaches |
| `ptx OUTPUT [--revision REV] [--compare FILE]` | [offline, uncached PTX](docs/development.md#compare-device-code) for both SM100 and GB10; exits 1 on any difference | before and after moving device code |
| `feature [QUERY]` | a quick check, not proof: the tests that exercise a named feature (`feature` alone lists them) | when a report names a flag or behavior |
| `real [--model M]` | a scripted conversation with a real Inkling, Qwen4 or Glimmer 1.5 (`glimmer` BF16, `glimmer-nvfp4` Meta NVFP4, `glimmer-nvfp4-kv` that with an NVFP4 KV cache) checkpoint's server: resume, tool call, edit, disconnect, and pictures for Glimmer; evidence in `agent_space/evidence/` | after changing chat, serving or the CLI |

A change to numerics needs the applicable GB200/GB300 fixture replays in `examples/` and a statement of what moved; a performance claim needs the skill's measurement definitions.
