"""Check the native Qwen4 verification graph at the benchmark's fixed prefix.

`confirm` repeats the independent random-seed frequency test. `replay` uses the original
consecutive speculative seeds and records the target's actual inputs and logits inside a
second graph. `seeds` compares predeclared adjacent and random seed cohorts on one graph.
These are correctness checks, not performance measurements.
"""

import hashlib
import json
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from mega_decode.command_line import check_arguments


class Check(StrEnum):
    confirm = "confirm"
    replay = "replay"
    seeds = "seeds"


def main(
    check: Check,
    checkpoint: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    json_out: Annotated[Path, typer.Option()],
    draws: Annotated[int | None, typer.Option(min=1)] = None,
):
    fixture = json.loads(FIXTURE.read_text())
    ids, anchor, _ = fixed_context(fixture["cases"][DIST_CASE])
    policy = checkpoint_settings(checkpoint)
    device = current_device()
    conversation = load_chats(checkpoint, fixture, policy, plain=False, device=device)["spec"]
    qwen_spec.check_rewind(
        conversation.model.backend.weights.config, 1 + conversation.tokens_per_step()
    )
    draws = draws or (16384 if check is Check.confirm else 4096)
    result = {
        "provenance": sampling_provenance(
            checkpoint,
            policy,
            device=device,
            check=check.value,
            draws=draws,
            case=DIST_CASE,
            prefix_tokens=len(ids),
            anchor=anchor,
            extra_sources=(Path(__file__),),
        ),
        "checkpoint": checkpoint.name,
    }
    run = {Check.confirm: confirmation, Check.replay: replay_check, Check.seeds: seed_cohorts}[
        check
    ]
    result.update(run(conversation, ids, anchor, policy, draws))
    json_out.write_text(json.dumps(result, indent=2) + "\n")
    if check is Check.replay and any(
        p["bitwise_different_rows"] or p["different_committed_steps_vs_production"]
        for p in result["passes"].values()
    ):
        raise ValueError(f"Replay mismatch; see {json_out}")


if __name__ == "__main__":
    check_arguments(main)  # --help and mistyped options exit here, before the slow imports

import numpy as np
import torch
from bench_qwen4_sampling import (
    DIST_CASE,
    FIXTURE,
    MC_REPS,
    SEED,
    checked_law,
    checkpoint_settings,
    compare_draws,
    fixed_context,
    goodness_of_fit,
    load_chats,
    observed_pair,
    replay,
    sampling_provenance,
    second_token_test,
    target_row,
)

from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import sampling
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import spec as qwen_spec

CONFIRM_SEED = 20261214
RANDOM_63_SEED = 20261215
COHORT_SIZE = 4096
# The 4096-seed benchmark drew plain first (SEED + 100), then speculative.
FIRST_SPEC_SEED = SEED + 100 + COHORT_SIZE


def confirmation_seeds(draws: int) -> np.ndarray:
    seeds = np.random.Generator(np.random.PCG64(CONFIRM_SEED)).integers(
        2**48, 2**62, size=(draws, 2)
    )
    assert len(np.unique(seeds)) == seeds.size
    return seeds


def token_contrast(count: int, draws: int, probability: float) -> dict:
    expected = draws * probability
    return {
        "observed": count,
        "expected": expected,
        "frequency_minus_target": count / draws - probability,
        "standardized_residual": (count - expected) / np.sqrt(expected * (1 - probability)),
    }


def confirmation(
    conversation: driver.Chat, ids: list[int], anchor: int, policy: driver.Sampling, draws: int
) -> dict:
    backend = conversation.model.backend
    backend.prefill(ids, 0)
    logits = target_row(backend, len(ids), anchor).clone()
    law = checked_law(logits, policy)
    backend.prefill(ids, 0)
    pos = torch.tensor([len(ids)], device=backend.weights.embed.device, dtype=torch.int32)
    backend.reserve_steps(1)
    _, q = backend.drafter.sample(pos.new_tensor([anchor], dtype=torch.long), pos, policy)
    q = q[0].double().cpu().numpy()
    q /= q.sum()
    keep = np.minimum(law, q)
    seed_pairs = confirmation_seeds(draws)
    fresh = set(np.linspace(0, draws - 1, min(8, draws), dtype=int))
    widths, samples, control, accepted, rejected = (Counter() for _ in range(5))
    observations = defaultdict(Counter)
    backend.prefill(ids, 0)
    for j, (spec_seed, control_seed) in enumerate(seed_pairs):
        steps = list(replay(conversation, policy, len(ids), anchor, spec_seed))
        if j in fresh:
            backend.prefill(ids, 0)
            assert steps == list(replay(conversation, policy, len(ids), anchor, spec_seed))
        width = len(steps[0])
        first, route, second = observed_pair(steps)
        widths[width] += 1
        samples[first] += 1
        (accepted if width > 1 else rejected)[first] += 1
        observations[first, route][second] += 1
        torch.manual_seed(int(control_seed))
        draw, _ = sampling.sample_logits(logits, policy)
        control[draw.item()] += 1
    xs = sorted(set(np.flatnonzero(law)) | samples.keys() | control.keys())
    a = np.array([samples[t] for t in xs])
    d = np.array([control[t] for t in xs])
    lawx = law[xs]
    accept_reject = np.concatenate(([accepted[t] for t in xs], [rejected[t] for t in xs]))
    expected = np.concatenate((keep[xs], (law - keep)[xs]))
    index = xs.index(3065)
    observed, probability = int(a[index]), float(lawx[index])
    return {
        "spec_seed_range": "NumPy PCG64 integers [2**48,2**62), spec column 0 / control column 1",
        "seed": CONFIRM_SEED,
        "draws_per_backend": draws,
        "widths": widths,
        "token_ids": list(map(int, xs)),
        "spec_counts": a.tolist(),
        "plain_control_counts": d.tolist(),
        "p": lawx.tolist(),
        "q": q[xs].tolist(),
        "accepted_first": [accepted[t] for t in xs],
        "rejected_first": [rejected[t] for t in xs],
        "first_spec_gof_p": goodness_of_fit((a, lawx)),
        "first_control_gof_p": goodness_of_fit((d, lawx)),
        "accepted_rejected_joint_gof_p": goodness_of_fit((accept_reject, expected)),
        "direct_equal": compare_draws(a, d),
        "conditional_second": second_token_test(backend, ids, anchor, policy, observations),
        "prespecified_token_3065": token_contrast(observed, draws, probability),
    }


def capture_target(
    conversation: driver.Chat, policy: driver.Sampling
) -> tuple[driver.Chat, torch.Tensor, torch.Tensor]:
    """Capture a second decoder, identical except for device copies before acceptance."""
    backend = conversation.model.backend
    target = backend.decode.target
    device = backend.weights.embed.device
    blocks = torch.empty(backend.tokens_per_step, device=device, dtype=torch.long)
    logits = torch.empty(
        (backend.tokens_per_step, backend.weights.config.vocab_size),
        device=device,
        dtype=torch.float32,
    )

    def checkpoint(tokens: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = target(tokens, pos)
        assert result[0].dtype == logits.dtype and result[0].shape == logits.shape
        blocks.copy_(tokens)
        logits.copy_(result[0])
        return result

    tapped = driver.Chat(conversation.model)
    backend.decode.target = checkpoint
    try:
        tapped.decoder(policy)
    finally:
        backend.decode.target = target
    return tapped, blocks, logits


def replay_check(
    conversation: driver.Chat, ids: list[int], anchor: int, policy: driver.Sampling, draws: int
) -> dict:
    backend = conversation.model.backend
    tapped, blocks, captured = capture_target(conversation, policy)
    seeds = range(FIRST_SPEC_SEED, FIRST_SPEC_SEED + draws)
    fresh_trials = set(np.linspace(0, draws - 1, min(8, draws), dtype=int))
    expected_steps = {}
    pairs = defaultdict(Counter)
    widths = Counter()
    backend.prefill(ids, 0)
    for i, seed in enumerate(seeds):
        steps = list(replay(conversation, policy, len(ids), anchor, seed))
        if i in fresh_trials:
            backend.prefill(ids, 0)
            assert steps == list(replay(conversation, policy, len(ids), anchor, seed))
        expected_steps[seed] = steps
        first, route, second = observed_pair(steps)
        widths[len(steps[0])] += 1
        pairs[first, route][second] += 1

    # Construct references outside the measured replays; each starts from a new prefill.
    backend.prefill(ids, 0)
    reference = {"first": target_row(backend, len(ids), anchor).cpu().numpy()}
    for first, route in sorted(pairs):
        backend.prefill(ids, 0)
        reference[f"{first}/{route}"] = (
            target_row(backend, len(ids), anchor, first, next_block=route == "next_verify")
            .cpu()
            .numpy()
        )

    def check_pass(mode: str) -> dict:
        row_counts, mismatches, examples = Counter(), Counter(), {}
        # The input checkpoint also detects a stale capture and counts real (not dummy) suffixes.
        distinct_blocks = defaultdict(set)
        draw_mismatches = 0

        def compare(key: str, row: torch.Tensor, block: list[int], seed: int) -> None:
            actual = row.cpu().numpy()
            ref = reference[key]
            assert actual.dtype == ref.dtype == np.float32 and actual.shape == ref.shape
            distinct_blocks[key].add(tuple(block))
            row_counts[key] += 1
            if not np.array_equal(actual.view(np.uint32), ref.view(np.uint32)):
                mismatches[key] += 1
                if key not in examples:
                    different = np.flatnonzero(actual.view(np.uint32) != ref.view(np.uint32))
                    token = int(different[0])
                    examples[key] = {
                        "seed": seed,
                        "block": block,
                        "different_elements": len(different),
                        "token_id": token,
                        "actual": float(actual[token]),
                        "reference": float(ref[token]),
                    }

        backend.prefill(ids, 0)
        for seed in reversed(seeds) if mode == "reverse_rewind" else seeds:
            if mode == "fresh_prefill":
                backend.prefill(ids, 0)
            # Poison the checkpoints: neither a capture-time value nor a previous replay can pass.
            blocks.fill_(-1)
            captured.fill_(float("nan"))
            steps = replay(tapped, policy, len(ids), anchor, seed)
            first_step = next(steps)
            block = blocks.tolist()
            first = first_step[0]
            assert block[0] == anchor
            compare("first", captured[0], block, seed)
            if len(first_step) == 1:
                blocks.fill_(-1)
                captured.fill_(float("nan"))
                second_step = next(steps)
                block = blocks.tolist()
                assert block[0] == first
                compare(f"{first}/next_verify", captured[0], block, seed)
                committed = [first_step, second_step]
            else:
                assert block[1] == first
                compare(f"{first}/same_verify", captured[1], block, seed)
                committed = [first_step]
            draw_mismatches += committed != expected_steps[seed]
        print(
            f"{mode}: {sum(row_counts.values())} rows; {sum(mismatches.values())} unequal",
            flush=True,
        )
        return {
            "seeds": draws,
            "different_committed_steps_vs_production": draw_mismatches,
            "checked_rows": row_counts,
            "bitwise_different_rows": sum(mismatches.values()),
            "different_by_context": mismatches,
            "first_mismatch_examples": examples,
            "distinct_verify_blocks_by_context": {
                key: len(v) for key, v in distinct_blocks.items()
            },
        }

    return {
        "seed_range_inclusive": [seeds.start, seeds.stop - 1],
        "reference": "fresh prefill, native target_row with dummy suffix; same_verify row 1 or next_verify row 0",
        "reference_row_sha256": {
            key: hashlib.sha256(row.tobytes()).hexdigest() for key, row in reference.items()
        },
        "prespecified_reference_logits": {
            key: {str(token): float(reference[key][token]) for token in tokens}
            for key, tokens in (("first", [2716, 3065]), ("2716/same_verify", [2243, 4087]))
            if key in reference
        },
        "logit_dtype": str(reference["first"].dtype),
        "vocab_size": len(reference["first"]),
        "production_widths": widths,
        "production_conditional_counts": {
            f"{first}/{route}": counts for (first, route), counts in sorted(pairs.items())
        },
        "passes": {
            mode: check_pass(mode) for mode in ("rewind", "reverse_rewind", "fresh_prefill")
        },
    }


def lag_one(hits: np.ndarray) -> dict:
    """Conditional permutation test for adjacent occurrences of first ID 3065 at fixed count."""

    def pairs(x):
        return np.count_nonzero(x[:-1] & x[1:])

    rng = np.random.default_rng(SEED)
    n = int(hits.sum())
    expected = n * (n - 1) / hits.size
    observed = pairs(hits)
    null = np.array([pairs(rng.permutation(hits)) for _ in range(MC_REPS)])
    return {
        "adjacent_3065_pairs": int(observed),
        "conditional_expected": expected,
        "two_sided_p": (1 + np.count_nonzero(abs(null - expected) >= abs(observed - expected)))
        / (MC_REPS + 1),
    }


def seed_cohorts(
    conversation: driver.Chat, ids: list[int], anchor: int, policy: driver.Sampling, draws: int
) -> dict:
    """A single bounded follow-up to the original pair of low GOF p-values."""
    if draws != COHORT_SIZE:
        raise ValueError(f"the seed-cohort study is fixed at {COHORT_SIZE} draws per cohort")
    names = ("original", "adjacent_1", "adjacent_2")
    cohorts = {
        name: FIRST_SPEC_SEED + i * draws + np.arange(draws) for i, name in enumerate(names)
    }
    cohorts["random_63"] = np.random.Generator(np.random.PCG64(RANDOM_63_SEED)).integers(
        0, 2**63, size=draws, dtype=np.int64
    )
    confirmation = confirmation_seeds(16384)
    # Only the explicitly overlapping subset may reuse a seed (including control draws).
    assert (
        np.unique(np.concatenate([*cohorts.values(), confirmation.ravel()])).size
        == 4 * draws + confirmation.size
    )
    cohorts["confirmation_subset"] = confirmation[:draws, 0]

    backend = conversation.model.backend
    backend.prefill(ids, 0)
    law = checked_law(target_row(backend, len(ids), anchor), policy)
    results = {}
    for name, seeds in cohorts.items():
        backend.prefill(ids, 0)
        observations = defaultdict(Counter)
        first_ids = np.empty(draws, dtype=np.int64)
        for j, seed in enumerate(seeds):
            first, route, second = observed_pair(
                list(replay(conversation, policy, len(ids), anchor, seed))
            )
            first_ids[j] = first
            observations[first, route][second] += 1
        counts = np.bincount(first_ids, minlength=len(law))
        xs = np.flatnonzero((counts != 0) | (law != 0))
        first_p = goodness_of_fit((counts[xs], law[xs]))
        conditional = second_token_test(backend, ids, anchor, policy, observations)
        second_p = conditional["goodness_of_fit_p"]
        focus = next(
            c
            for c in conditional["contexts"]
            if c["first_id"] == 2716 and c["second_forward"] == "same_verify"
        )
        assert focus["token_ids"] == [2243, 4087]
        a, b = focus["counts"]
        p, q = focus["target_probability"]
        result = results[name] = {
            "seeds_sha256_le_uint64": hashlib.sha256(seeds.astype("<u8").tobytes()).hexdigest(),
            "first_and_last_seed": [int(seeds[0]), int(seeds[-1])],
            "token_ids": xs.tolist(),
            "first_counts": counts[xs].tolist(),
            "first_target_probability": law[xs].tolist(),
            "first_gof_p": first_p,
            "conditional_second": conditional,
            "token_3065": token_contrast(int(counts[3065]), draws, float(law[3065])),
            "after_2716_log_ratio_2243_over_4087": {
                "observed": float(np.log(a / b)),
                "target": float(np.log(p / q)),
            },
        }
        if name in names[1:] and min(first_p, second_p) < 0.01:
            result["lag_one"] = lag_one(first_ids == 3065)
        print(f"{name}: first p={first_p}, conditional second p={second_p}", flush=True)
    return {
        "design": {
            "cohort_size": draws,
            "consecutive_seed_blocks": [
                [int(cohorts[name][0]), int(cohorts[name][-1])] for name in names
            ],
            "random_63": f"NumPy PCG64({RANDOM_63_SEED}), integers [0,2**63)",
            "confirmation_subset": f"first {draws} of 16384 PCG64({CONFIRM_SEED}) paired seeds [2**48,2**62), spec column 0",
            "multiplicity": "10 unadjusted omnibus GOF p-values and 10 descriptive contrasts (2 of each per cohort). The original was selected after inspecting its cells and contexts. The confirmation subset is not independent of the 16384-seed confirmation. Only adjacent cohorts with either p < 0.01 receive one exploratory lag-1 permutation test of first ID 3065; no further draws.",
            "mc_replicates": MC_REPS,
        },
        "cohorts": results,
    }


if __name__ == "__main__":
    with torch.no_grad():
        typer.run(main)
