"""Validate and merge independently generated final-scale UFID shards."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from analysis.ufid_blackbox.core import read_jsonl, write_json, write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_dir", type=Path, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    return parser


def merge_shards(experiment_dir: Path, num_shards: int) -> tuple[int, int]:
    if num_shards < 1:
        raise ValueError("--num_shards must be at least 1")
    reference_config = None
    merged_rows: list[dict] = []
    seen_keys: set[tuple[str, int, int]] = set()

    for shard_index in range(num_shards):
        shard_dir = experiment_dir / "shards" / f"shard_{shard_index:05d}"
        config_path = shard_dir / "generation_config.json"
        manifest_path = shard_dir / "manifest.jsonl"
        if not config_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Shard {shard_index} is incomplete: expected {config_path} and {manifest_path}"
            )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if int(config.get("num_generation_shards", 1)) != num_shards:
            raise ValueError(f"Shard {shard_index} was not configured for {num_shards} shards")
        if reference_config is None:
            reference_config = config
        elif config != reference_config:
            raise ValueError(f"Shard {shard_index} generation config differs from shard 0")

        relative_prefix = shard_dir.relative_to(experiment_dir)
        for row in read_jsonl(manifest_path):
            if int(row.get("shard_index", -1)) != shard_index:
                raise ValueError(f"Row {row.get('group_id')} has the wrong shard index")
            key = (
                str(row["group_id"]),
                int(row["repeat"]),
                int(row["variant_index"]),
            )
            if key in seen_keys:
                raise ValueError(f"Duplicate generated image across shards: {key}")
            seen_keys.add(key)
            rewritten = dict(row)
            rewritten["image_path"] = (relative_prefix / row["image_path"]).as_posix()
            if not (experiment_dir / rewritten["image_path"]).is_file():
                raise FileNotFoundError(
                    f"Missing generated image: {experiment_dir / rewritten['image_path']}"
                )
            merged_rows.append(rewritten)

    assert reference_config is not None
    variants = len(reference_config["phrases"]) + 1
    repeats = int(reference_config["num_seed_repeats"])
    expected_groups = int(reference_config["num_clean_prompts"]) + int(
        reference_config["num_backdoor_prompts"]
    )
    expected_rows = expected_groups * variants * repeats
    if len(merged_rows) != expected_rows:
        raise ValueError(
            f"Merged {len(merged_rows)} images, expected {expected_rows} "
            f"({expected_groups} groups x {variants} variants x {repeats} repeats)"
        )

    members: dict[tuple[str, int], list[int]] = defaultdict(list)
    group_roles = {}
    for row in merged_rows:
        members[(row["group_id"], int(row["repeat"]))].append(
            int(row["variant_index"])
        )
        group_roles[row["group_id"]] = (
            row["split"],
            row["role"],
            int(row["label"]),
        )
    expected_variants = list(range(variants))
    incomplete = {
        key: sorted(indices)
        for key, indices in members.items()
        if sorted(indices) != expected_variants
    }
    if incomplete:
        first_key = next(iter(incomplete))
        raise ValueError(f"Incomplete generated group {first_key}: {incomplete[first_key]}")

    counts = Counter(group_roles.values())
    expected_counts = {
        ("clean", "test", 0): int(reference_config["num_clean_prompts"]),
        ("backdoor", "test", 1): int(reference_config["num_backdoor_prompts"]),
    }
    if int(reference_config["calibration_size"]) > 0:
        expected_counts = {
            ("clean", "test", 0): int(reference_config["num_clean_prompts"])
            - int(reference_config["calibration_size"]),
            ("clean", "calibration", 0): int(reference_config["calibration_size"]),
            ("backdoor", "test", 1): int(reference_config["num_backdoor_prompts"]),
        }
    if dict(counts) != expected_counts:
        raise ValueError(f"Merged group counts are {dict(counts)}, expected {expected_counts}")

    merged_rows.sort(
        key=lambda row: (
            row.get("benchmark_index") is None,
            row.get("benchmark_index", -1),
            row["role"] != "calibration",
            row["split"],
            int(row["source_index"]),
            int(row["repeat"]),
            int(row["variant_index"]),
        )
    )
    write_json(experiment_dir / "generation_config.json", reference_config)
    write_jsonl(experiment_dir / "manifest.jsonl", merged_rows)
    return expected_groups, len(merged_rows)


def main() -> None:
    args = build_parser().parse_args()
    groups, images = merge_shards(args.experiment_dir, args.num_shards)
    print(
        f"Merged {args.num_shards} shards: {groups} groups and {images} images "
        f"are ready for scoring in {args.experiment_dir}."
    )


if __name__ == "__main__":
    main()
