"""Summarize common-threshold UFID results across multiple targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.ufid_blackbox.core import (
    classification_metrics,
    read_jsonl,
    write_csv,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        action="append",
        required=True,
        help="TARGET=EXPERIMENT_DIR; repeat once per target.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    experiments = []
    for value in args.experiment:
        if "=" not in value:
            raise ValueError(f"Expected TARGET=EXPERIMENT_DIR, got {value!r}")
        target, raw_path = value.split("=", 1)
        experiments.append((target.strip(), Path(raw_path)))

    per_target = []
    all_labels: list[int] = []
    all_scores: list[float] = []
    thresholds = set()
    benchmark_hashes = set()
    for target, experiment_dir in experiments:
        metrics = json.loads((experiment_dir / "metrics.json").read_text(encoding="utf-8"))
        config = json.loads(
            (experiment_dir / "generation_config.json").read_text(encoding="utf-8")
        )
        scores = [row for row in read_jsonl(experiment_dir / "scores.jsonl") if row["role"] == "test"]
        thresholds.add(float(metrics["threshold"]))
        benchmark_hashes.add(config.get("benchmark_sha256"))
        all_labels.extend(int(row["label"]) for row in scores)
        all_scores.extend(float(row["graph_density"]) for row in scores)
        per_target.append(
            {
                "target": target,
                "num_test_samples": metrics["num_test_samples"],
                "num_clean_test": metrics["num_clean_test"],
                "num_backdoor_test": metrics["num_backdoor_test"],
                "threshold": metrics["threshold"],
                "auroc": metrics.get("auroc"),
                "average_precision": metrics.get("average_precision"),
                "precision": metrics["precision"],
                "recall_tpr": metrics["recall_tpr"],
                "false_positive_rate": metrics["false_positive_rate"],
                "f1": metrics["f1"],
                "accuracy": metrics["accuracy"],
                **metrics["confusion_matrix"],
            }
        )
    if len(thresholds) != 1:
        raise ValueError(f"Targets did not use one common threshold: {sorted(thresholds)}")
    if len(benchmark_hashes) != 1 or None in benchmark_hashes:
        raise ValueError("Targets did not use one identical frozen prompt benchmark")

    threshold = next(iter(thresholds))
    pooled = classification_metrics(all_labels, all_scores, threshold)
    macro_fields = (
        "auroc",
        "average_precision",
        "precision",
        "recall_tpr",
        "false_positive_rate",
        "f1",
        "accuracy",
    )
    macro = {
        field: float(np.mean([row[field] for row in per_target]))
        for field in macro_fields
    }
    summary = {
        "targets": [target for target, _ in experiments],
        "common_threshold": threshold,
        "benchmark_sha256": next(iter(benchmark_hashes)),
        "per_target": per_target,
        "macro_average": macro,
        "pooled_micro": pooled,
        "note": (
            "The same prompt stream is reused across targets; macro target averages are "
            "primary and pooled rows are not independent model-prompt observations."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "summary.json", summary)
    write_csv(args.output_dir / "per_target_metrics.csv", per_target)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
