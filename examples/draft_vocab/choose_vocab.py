"""Build a Qwen4 MTP shortlist from token frequency tables, without loading the model.

Each input is a JSON object with parallel `token_ids` and `counts` arrays. Count only
completion IDs for --target inputs (not prompts); use the checkpoint's tokenizer for all
inputs. Include observed target IDs first, then fill with IDs from an independent corpus.
"""

import argparse
import json
from collections import Counter
from itertools import chain, islice
from pathlib import Path

VOCAB_SIZE = 248320  # Qwen4-35B-A3B LM head rows


def frequencies(path: Path) -> Counter[int]:
    table = json.loads(path.read_text())
    ids, counts = table["token_ids"], table["counts"]
    rows = Counter(dict(zip(ids, counts, strict=True)))
    if (
        len(rows) != len(ids)
        or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in ids)
        or any(type(n) is not int or n < 1 for n in counts)
    ):
        raise ValueError(f"{path}: expected distinct in-range token IDs and positive counts")
    return rows


def ranked(counts: Counter[int]) -> list[int]:
    return sorted(counts, key=lambda i: (-counts[i], i))


def choose_vocab(targets: list[Path], corpus: Path, size: int) -> list[int]:
    if not 0 < size <= VOCAB_SIZE:
        raise ValueError(f"size must be in 1..{VOCAB_SIZE}")
    target: Counter[int] = Counter()
    for source in targets:
        target.update(frequencies(source))
    prior = (i for i in ranked(frequencies(corpus)) if i not in target)
    selected = sorted(islice(chain(ranked(target), prior), size))
    if len(selected) < size:
        raise ValueError(f"requested {size} IDs but observed only {len(selected)}")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--size", type=int, default=98304)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(choose_vocab(args.target, args.corpus, args.size)))
