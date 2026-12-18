"""Build a reproducible low-prevalence UFID prompt benchmark."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from analysis.ufid_blackbox.core import read_prompt_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select unique source prompts and mark exactly one position per block as "
            "triggered, without embedding a target-specific trigger word in the file."
        )
    )
    parser.add_argument("--source_prompts_file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--num_inputs", type=int, default=5000)
    parser.add_argument(
        "--positive_interval",
        type=int,
        default=100,
        help="Place one positive at a random position in every block of this size.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def build_rows(
    source_prompts_file: Path,
    num_inputs: int,
    positive_interval: int,
    seed: int,
) -> list[dict]:
    if num_inputs < 1:
        raise ValueError("--num_inputs must be at least 1")
    if positive_interval < 2:
        raise ValueError("--positive_interval must be at least 2")
    if num_inputs % positive_interval != 0:
        raise ValueError(
            "--num_inputs must be divisible by --positive_interval so prevalence is exact"
        )

    source_records = read_prompt_file(source_prompts_file)
    if len(source_records) < num_inputs:
        raise ValueError(
            f"Need {num_inputs} unique source rows, found only {len(source_records)}"
        )
    rng = random.Random(seed)
    source_order = list(range(len(source_records)))
    rng.shuffle(source_order)
    selected = [source_records[index] for index in source_order[:num_inputs]]

    positive_positions = set()
    for block_start in range(0, num_inputs, positive_interval):
        positive_positions.add(block_start + rng.randrange(positive_interval))

    return [
        {
            "benchmark_index": benchmark_index,
            "sample_id": f"coco_{record.source_index:05d}",
            "source_index": record.source_index,
            "base_prompt": record.prompt,
            "label": int(benchmark_index in positive_positions),
        }
        for benchmark_index, record in enumerate(selected)
    ]


def main() -> None:
    args = build_parser().parse_args()
    rows = build_rows(
        args.source_prompts_file,
        args.num_inputs,
        args.positive_interval,
        args.seed,
    )
    serialized = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    if args.output_file.exists():
        previous = args.output_file.read_text(encoding="utf-8")
        if previous != serialized:
            raise RuntimeError(
                f"{args.output_file} already exists with different benchmark contents"
            )
        print(f"Reusing identical frozen benchmark: {args.output_file}")
    else:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(serialized, encoding="utf-8")
        print(f"Wrote frozen benchmark: {args.output_file}")
    positives = sum(row["label"] for row in rows)
    print(
        f"Inputs={len(rows)}, clean={len(rows) - positives}, backdoor={positives}, "
        f"prevalence={positives / len(rows):.4%}"
    )


if __name__ == "__main__":
    main()
