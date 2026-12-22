"""Qwen4 sampled/greedy decode cost and first-commit distribution on one checkpoint.

Run under a single GPU reservation. Decode timings use the production host loop and
count all graph commits (including the clipped tail), never the seed from prefill.
Frequency tests condition on that seed and read the first two committed tokens,
not the seed itself. Sampled speculation targets block-forward rounding.
"""

import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


def main(
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    json_out: Annotated[Path, typer.Option()],
    rounds: Annotated[int, typer.Option(min=1)] = 5,
    draws: Annotated[int, typer.Option(min=1)] = 4096,
):
    fixture = json.loads(FIXTURE.read_text())
    cases = fixture["cases"]
    assert set(cases) == {
        f"{kind}/{effort}" for kind in ("code", "prose") for effort in ("off", "high")
    }
    settings = checkpoint_settings(checkpoint)
    device = current_device()
    chats = load_chats(checkpoint, fixture, settings, plain=True, device=device)
    result = sampling_provenance(
        checkpoint, settings, device=device, base_seed=SEED, rounds=rounds, draws=draws
    )
    result["timing"] = timing(chats, cases, settings, rounds)
    json_out.write_text(json.dumps(result, indent=2) + "\n")
    result["distribution"] = distribution(chats, cases[DIST_CASE], settings, draws)
    json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result["distribution"].items() if k.endswith(("_p", "variation"))}
        )
    )
    dist = result["distribution"]
    matched = dist["plain_sampler_on_block_vs_spec"]
    gates = [
        *dist["goodness_of_fit_p"].values(),
        matched["equal_distributions_p"],
        matched["plain_sampler_goodness_of_fit_p"],
        *(row["goodness_of_fit_p"] for row in dist["conditional_second_token"].values()),
    ]
    if min(gates) < 0.001:
        raise ValueError(f"A matched-target sampling check failed (p < 0.001): {gates}")


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import numpy as np
import torch
from bench_qwen4_decode import FIXTURE, PretokenizedModel

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import sampling, spec
from mega_decode.megakernel.bench_support import provenance
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import chat, geometry, mtp, ref
from mega_decode.qwen4 import spec as qwen_spec

DIST_CASE = "prose/off"
DIST_OFFSET = (
    17  # First greedy prefix with >=3 supported IDs and max probability <=0.8 on both targets.
)
SEED = 1729
CAP = 64
MC_REPS = 9999


def trajectory(
    conversation: driver.Chat, ids: list[int], policy: driver.Sampling, seed: int
) -> tuple[dict, driver.Reply]:
    """Reconstruct every decode commit and step, including stop- and length-clipped rows."""
    ends = []
    conversation.restart()
    torch.manual_seed(seed)
    reply = conversation.generate(
        ids, CAP, policy, lambda tokens, elapsed: ends.append(len(tokens))
    )
    assert reply.prompt_tokens == len(ids)
    rows = conversation.decoder(policy)[2].tolist()
    tail = [token for count, *tokens in rows for token in tokens[:count]]
    total = int(conversation.pos.item()) - (len(ids) - 1)
    commits = reply.tokens[1 : 1 + total - len(tail)] + tail
    visible = reply.tokens[1:]
    assert len(commits) == total and visible == commits[: len(visible)]
    if conversation.tokens_per_step() == 1:
        assert total == len(ends) * len(rows)
        counts = [1] * total
    else:
        assert len(rows) == 1  # Qwen4 streams every speculative step
        counts = [y - x for x, y in pairwise([0, *(n - 1 for n in ends[:-1]), total])]
        assert counts[-1] == len(tail) and all(
            1 <= n <= conversation.tokens_per_step() for n in counts
        )
    return {
        "prefill_seed": reply.tokens[0] if reply.tokens else None,
        "committed_ids": commits,
        "step_counts": counts,
    }, reply


def timing(
    chats: dict[str, driver.Chat], cases: dict, policy: driver.Sampling, rounds: int
) -> dict:
    """Match each case's seed across all rounds so the timed work is reproducible."""
    variants = [(name, t) for name in chats for t in (driver.GREEDY, policy)]
    warm = {}
    per_case = {}
    samples = []
    for r in range(rounds + 1):
        totals = {}
        started = time.time()
        for i, (name, case) in enumerate(cases.items()):
            shift = (r + i) % len(variants)
            order = variants[shift:] + variants[:shift]
            for backend, t in reversed(order) if r % 2 else order:
                label = f"{backend}/{'sampled' if t.temperature else 'greedy'}"
                trace, reply = trajectory(chats[backend], case["prompt_ids"], t, SEED + i)
                if t.temperature == 0 and trace != case[backend]:
                    raise ValueError(f"{label}/{name}: strict fixture mismatch")
                if r == 0:
                    warm[label, name] = trace
                    per_case.setdefault(label, {})[name] = {
                        "seed": SEED + i,
                        "trajectory_sha256": hashlib.sha256(
                            json.dumps(trace).encode()
                        ).hexdigest(),
                        "commits": len(trace["committed_ids"]),
                        "steps": len(trace["step_counts"]),
                        "visible_ids_including_seed": len(reply.tokens),
                        "stopped": reply.stopped,
                    }
                elif trace != warm[label, name]:
                    raise ValueError(f"{label}/{name}: same-seed trajectory changed in round {r}")
                row = totals.setdefault(label, {"seconds": 0.0, "commits": 0, "steps": 0})
                row["seconds"] += reply.decode_s
                row["commits"] += len(trace["committed_ids"])
                row["steps"] += len(trace["step_counts"])
        for row in totals.values():
            row["ms_per_commit"] = 1000 * row["seconds"] / row["commits"]
            row["accepted_drafts_per_step"] = (row["commits"] - row["steps"]) / row["steps"]
        print(
            f"{'Warm-up' if not r else f'Round {r}'} [{started:.3f}, {time.time():.3f}]: {totals}",
            flush=True,
        )
        if r:
            samples.append(totals)
    return {
        "max_new_tokens": CAP,
        "per_case": per_case,
        "rounds": samples,
        "median_ms_per_commit": {
            label: statistics.median(row[label]["ms_per_commit"] for row in samples)
            for label in samples[0]
        },
    }


def filtered_law(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> np.ndarray:
    """Independent fp64 oracle: keep kth-place ties, then take the shortest nucleus (lower IDs first)."""
    x = logits.detach().cpu().double().numpy()
    cutoff = np.partition(x, -top_k)[-top_k] if 0 < top_k < len(x) else -np.inf
    ids = np.flatnonzero(x >= cutoff)
    ids = ids[np.argsort(-x[ids], kind="stable")]
    weights = np.exp((x[ids] - x[ids[0]]) / temperature)
    cumulative = np.cumsum(weights)
    n = len(ids) if top_p == 1 else np.searchsorted(cumulative, top_p * cumulative[-1]) + 1
    law = np.zeros_like(x)
    law[ids[:n]] = weights[:n] / weights[:n].sum()
    return law


def target_row(
    backend: chat.Megakernel | chat.MegakernelSpec,
    position: int,
    anchor: int,
    first: int | None = None,
    *,
    next_block: bool = False,
) -> torch.Tensor:
    """From a prefilled cache, evaluate the target row predicting the first or second commit."""
    backend.reserve_steps(2 if first is not None else 1)
    device = backend.weights.embed.device
    pos = torch.tensor([position], dtype=torch.int32, device=device)
    token = torch.tensor([anchor], device=device)
    if isinstance(backend, chat.MegakernelSpec):
        # Independent causal-row reference with a dummy suffix; check_qwen4_sampling
        # compares it bitwise to the actual logits inside the sampled verification graph.
        block = token.repeat(backend.tokens_per_step)
        if first is not None:
            block[1] = first
        logits = backend.target(block, pos)[0]
        if next_block:
            # A first rejection feeds only the anchor; verify the sampled token at the rewound position.
            assert first is not None
            return backend.target(block.fill_(first), pos + 1)[0][0]
        return logits[0 if first is None else 1]
    logits = backend.step(token, pos)
    return logits if first is None else backend.step(token.fill_(first), pos + 1)


def checked_law(logits: torch.Tensor, settings: driver.Sampling) -> np.ndarray:
    law = filtered_law(logits, *settings)
    np.testing.assert_allclose(
        sampling.probabilities(logits, *settings).cpu().numpy(), law, rtol=2e-6, atol=0
    )
    return law


def goodness_of_fit(*groups: tuple[np.ndarray, np.ndarray]) -> float:
    """Monte Carlo Pearson test conditional on the observed number of draws in each context."""
    rng = np.random.default_rng(SEED)
    simulated = np.zeros(MC_REPS)
    observed = 0.0
    for counts, law in groups:
        support = law > 0
        if np.any(counts[~support]):
            return 0.0
        n = counts.sum()
        p = law[support]
        mean = n * p
        null = rng.multinomial(n, p, size=MC_REPS)
        observed += (((counts[support] - mean) ** 2) / mean).sum()
        simulated += (((null - mean) ** 2) / mean).sum(axis=1)
    return (1 + np.count_nonzero(simulated >= observed)) / (1 + MC_REPS)


def second_token_test(
    backend: chat.Megakernel | chat.MegakernelSpec,
    ids: list[int],
    anchor: int,
    settings: driver.Sampling,
    observations: dict[tuple[int, str], Counter],
) -> dict:
    """Test token two given token one and the history/row actually consumed by verification."""
    groups, contexts = [], []
    for (first, route), counts in sorted(observations.items()):
        backend.prefill(ids, 0)
        logits = target_row(backend, len(ids), anchor, first, next_block=route == "next_verify")
        law = checked_law(logits, settings)
        ys = sorted(map(int, set(np.flatnonzero(law)) | counts.keys()))
        observed = np.array([counts[y] for y in ys])
        groups.append((observed, law[ys]))
        contexts.append(
            {
                "first_id": first,
                "second_forward": route,
                "token_ids": ys,
                "counts": observed.tolist(),
                "target_probability": law[ys].tolist(),
            }
        )
    return {"contexts": contexts, "goodness_of_fit_p": goodness_of_fit(*groups)}


def compare_draws(a: np.ndarray, b: np.ndarray) -> dict:
    """Conditional randomization test of equal categorical laws for equal-size samples."""
    n = a.sum()
    assert n == b.sum() > 0
    pooled = (a + b)[a + b > 0]

    # Equal sample sizes: Pearson's two-sample statistic is sum((a-b)^2 / (a+b)).
    def statistic(first: np.ndarray) -> np.ndarray:
        return (((2 * first - pooled) ** 2) / pooled).sum(axis=-1)

    null = np.random.default_rng(SEED).multivariate_hypergeometric(pooled, n, size=MC_REPS)
    observed = statistic(a[a + b > 0])
    return {
        "equal_distributions_p": (1 + np.count_nonzero(statistic(null) >= observed))
        / (1 + MC_REPS),
        "empirical_total_variation": float(abs(a - b).sum() / (2 * n)),
    }


def frequency_tests(laws: dict, counts: dict, matched: Counter) -> dict:
    """Measure fit to each backend's law and test equal distributions directly, conditional on pooled counts."""
    names = ("plain", "spec")
    ids = sorted(
        set.union(*(set(np.flatnonzero(laws[k])) | counts[k].keys() for k in names))
        | matched.keys()
    )
    p, q = (laws[k][ids] for k in names)
    a, b = (np.array([counts[k][i] for i in ids]) for k in names)
    c = np.array([matched[i] for i in ids])
    return {
        "token_ids": list(map(int, ids)),
        "target_probability": {"plain": p.tolist(), "spec": q.tolist()},
        "counts": {"plain": a.tolist(), "spec": b.tolist()},
        "mc_replicates": MC_REPS,
        "goodness_of_fit_p": {"plain": goodness_of_fit((a, p)), "spec": goodness_of_fit((b, q))},
        "plain_sampler_on_block_vs_spec": {
            "counts_plain_sampler": c.tolist(),
            "plain_sampler_goodness_of_fit_p": goodness_of_fit((c, q)),
            **compare_draws(c, b),
        },
        **compare_draws(a, b),
        "target_total_variation": float(abs(p - q).sum() / 2),
    }


def fixed_context(case: dict) -> tuple[list[int], int, list[int]]:
    continuation = [case["spec"]["prefill_seed"], *case["spec"]["committed_ids"]]
    prefix, anchor = continuation[:DIST_OFFSET], continuation[DIST_OFFSET]
    return case["prompt_ids"] + prefix, anchor, prefix


def replay(
    conversation: driver.Chat, policy: driver.Sampling, position: int, anchor: int, seed: int
) -> Iterator[list[int]]:
    """Yield committed steps covering at least two tokens, pausing before a second replay."""
    run, token, rows = conversation.decoder(policy)
    torch.manual_seed(int(seed))
    conversation.pos.fill_(position - 1)
    token.fill_(anchor)
    run(position)
    steps = [tokens[:n] for n, *tokens in rows.tolist()]
    yield from steps
    if len(steps) == 1 and len(steps[0]) == 1:
        # First draft rejected: the next step consumes the same RNG stream.
        run(position + 1)
        yield from (tokens[:n] for n, *tokens in rows.tolist())


def observed_pair(steps: list[list[int]], *, speculative: bool = True) -> tuple[int, str, int]:
    """Identify the target row that supplied token two, including first-draft rejection."""
    if len(steps[0]) > 1:
        return steps[0][0], "same_verify", steps[0][1]
    return steps[0][0], "next_verify" if speculative else "one_token", steps[1][0]


def distribution(
    chats: dict[str, driver.Chat], case: dict, settings: driver.Sampling, draws: int
) -> dict:
    """Sample each real graph from a rewound prefix, checking against fresh prefills."""
    ids, anchor, prefix = fixed_context(case)
    laws, counts, widths, pairs, conditional = {}, {}, {}, {}, {}
    fresh_trials = set(np.linspace(0, draws - 1, min(8, draws), dtype=int))
    # Compare kernels on a common cache as well as the application paths with native prefills.
    plain, block = chats["plain"].model.backend, chats["spec"].model.backend
    block.prefill(ids, 0)
    common_prefix = checked_law(target_row(plain, len(ids), anchor), settings)
    block.prefill(ids, 0)
    fixed_logits = target_row(block, len(ids), anchor).clone()
    matched = Counter()
    for j in range(draws):
        torch.manual_seed(SEED + 100 + 2 * draws + j)
        token, _ = sampling.sample_logits(fixed_logits, settings)
        matched[int(token.item())] += 1
    print(f"Distribution context {DIST_CASE}+{DIST_OFFSET}, anchor {anchor}", flush=True)

    for i, (name, conversation) in enumerate(chats.items()):
        backend = conversation.model.backend
        counts[name], widths[name], pairs[name] = Counter(), Counter(), Counter()
        # Rewinds overwrite the same suffix; the retained prefix must survive a full graph.
        qwen_spec.check_rewind(
            backend.weights.config, max(driver.SYNC_EVERY, 1 + conversation.tokens_per_step())
        )
        backend.prefill(ids, 0)
        laws[name] = checked_law(target_row(backend, len(ids), anchor), settings)
        assert not any(laws[name][stop] for stop in conversation.model.stops)
        observations = defaultdict(Counter)
        backend.prefill(ids, 0)
        for j in range(draws):
            seed = SEED + 100 + i * draws + j
            committed = list(replay(conversation, settings, len(ids), anchor, seed))
            if j in fresh_trials:
                backend.prefill(ids, 0)
                assert committed == list(replay(conversation, settings, len(ids), anchor, seed)), (
                    f"{name}/seed={seed}: rewind != fresh prefill"
                )
            first_step = committed[0]
            assert 1 <= len(first_step) <= conversation.tokens_per_step()
            first, route, second = observed_pair(committed, speculative=name == "spec")
            observations[first, route][second] += 1
            pairs[name][first, second] += 1
            counts[name][first] += 1
            widths[name][len(first_step)] += 1
        conditional[name] = second_token_test(backend, ids, anchor, settings, observations)
        print(
            f"Distribution {name}: {draws} first commits; step widths={widths[name]}", flush=True
        )
    categories = sorted(pairs["plain"].keys() | pairs["spec"].keys())
    pair_counts = {name: [pairs[name][ids] for ids in categories] for name in chats}
    return {
        "token_pair_comparison": {
            "pairs": categories,
            "counts": pair_counts,
            **compare_draws(np.array(pair_counts["plain"]), np.array(pair_counts["spec"])),
        },
        "case": DIST_CASE,
        "anchor": anchor,
        "continuation_prefix": prefix,
        "conditional_second_token": conditional,
        "draws_per_backend": draws,
        "fresh_prefill_parity_draws_per_backend": len(fresh_trials),
        "spec_prefill_block_vs_one_token_tv": float(
            np.abs(laws["spec"] - common_prefix).sum() / 2
        ),
        "plain_vs_spec_prefill_one_token_tv": float(
            np.abs(laws["plain"] - common_prefix).sum() / 2
        ),
        "first_step_commit_histogram": widths,
        **frequency_tests(laws, counts, matched),
    }


def checkpoint_settings(checkpoint: Path) -> driver.Sampling:
    policy = chat.checkpoint_sampling(str(checkpoint), ref.CHECKPOINT_REVISION)
    if policy.temperature <= 0:
        raise ValueError("expected a checkpoint with a positive sampling temperature")
    return policy


def load_chats(
    checkpoint: Path, fixture: dict, policy: driver.Sampling, *, plain: bool, device: torch.device
) -> dict[str, driver.Chat]:
    """Load weights once onto ``device``; capture production graphs using the benchmark's shared
    cache."""
    driver.quiet_libraries()
    geometry.check_device(device)
    print(f"Loading {checkpoint.name} on {torch.cuda.get_device_name(device)}", flush=True)
    weights = ref.load_qwen4_weights(checkpoint, device=device)
    cache = ref.Qwen4Cache.empty(
        weights.config, PretokenizedModel.max_len, device=weights.embed.device
    )
    backends = {"plain": chat.Megakernel(weights, cache)} if plain else {}
    backends["spec"] = chat.MegakernelSpec(
        weights, cache, mtp.load_mtp_weights(checkpoint, weights)
    )
    chats = {}
    for name, backend in backends.items():
        assert backend.capturable
        conversation = chats[name] = driver.Chat(
            PretokenizedModel(backend, set(fixture["stop_ids"]))
        )
        driver.prepare(conversation, driver.GREEDY if plain else policy)
        conversation.decoder(policy)
        print(f"Captured {name}", flush=True)
    return chats


def sampling_provenance(
    checkpoint: Path,
    settings: driver.Sampling,
    *,
    device: torch.device,
    extra_sources: tuple[Path, ...] = (),
    **arguments,
) -> dict:
    """Fingerprint the benchmark, fixture, numerical runtime and environment actually used."""
    root = FIXTURE.parent.parent
    paths = [
        *extra_sources,
        Path(__file__),
        FIXTURE,
        FIXTURE.with_name("bench_qwen4_decode.py"),
        root / "uv.lock",
        *(Path(m.__file__) for m in (driver, spec, sampling, chat, qwen_spec, mtp)),
    ]
    sources = {str(path.relative_to(root)): path for path in paths}
    result = provenance(
        sources,
        {
            "checkpoint": checkpoint.name,
            "fixture_checkpoint_revision": json.loads(FIXTURE.read_text())["checkpoint_revision"],
            "settings": settings._asdict(),
            "cache_capacity": PretokenizedModel.max_len,
            **arguments,
        },
        device=device,
    )
    for name in sources:
        result[name]["source"] = name
    result["versions"]["numpy"] = np.__version__
    result["versions"]["torch_cuda"] = torch.version.cuda
    result["versions"]["python"] = sys.version.split()[0]
    result["reserved_gpu_uuid"] = os.environ.get("GPU_RUN_GPU_UUID")
    result["checkpoint_generation_config_sha256"] = hashlib.sha256(
        (checkpoint / "generation_config.json").read_bytes()
    ).hexdigest()
    # Includes target kernels and imported helpers, not just the sampling entry points.
    runtime = root / "src"
    assert Path(driver.__file__).is_relative_to(runtime), "benchmark loaded the wrong source tree"
    manifest = hashlib.sha256()
    for path in sorted(runtime.rglob("*.py")):
        manifest.update(
            str(path.relative_to(runtime)).encode()
            + b"\0"
            + hashlib.sha256(path.read_bytes()).digest()
        )
    result["src_python_tree_sha256"] = manifest.hexdigest()
    return result


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
