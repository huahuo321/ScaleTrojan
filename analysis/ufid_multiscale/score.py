"""Score scale-wise UFID trajectories and evaluate vote/gate fusion rules."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.ufid_blackbox.core import (  # noqa: E402
    calibration_threshold,
    classification_metrics,
    graph_density,
    read_jsonl,
    write_csv,
    write_json,
    write_jsonl,
)
from analysis.ufid_blackbox.score import _distribution, _encode_images  # noqa: E402
from analysis.ufid_multiscale.core import (  # noqa: E402
    binary_decision_metrics,
    fuse_scale_flags,
    resolve_selected_scales,
)


def _plot_results(
    scale_rows: list[dict],
    metrics: dict,
    scale_schedule: list[list[int]],
    output_dir: Path,
) -> None:
    plot_cache = output_dir / ".plot_cache"
    plot_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(plot_cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(plot_cache / "xdg"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; skipping plots.")
        return

    num_scales = len(scale_schedule)
    x = np.arange(num_scales)
    fig, axis = plt.subplots(figsize=(9, 5))
    styles = (
        ("clean calibration", "calibration", 0, "tab:gray"),
        ("clean test", "test", 0, "tab:blue"),
        ("backdoor test", "test", 1, "tab:red"),
    )
    for label, role, target, color in styles:
        means, stds = [], []
        for scale_index in range(num_scales):
            values = [
                row["graph_density"]
                for row in scale_rows
                if row["scale_index"] == scale_index
                and row["role"] == role
                and row["label"] == target
            ]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values)))
        means_array = np.asarray(means)
        stds_array = np.asarray(stds)
        axis.plot(x, means_array, marker="o", label=label, color=color)
        axis.fill_between(
            x, means_array - stds_array, means_array + stds_array, alpha=0.15, color=color
        )
    selected = metrics["fusion_configuration"]["selected_scales"]
    axis.axvspan(selected[0] - 0.35, selected[-1] + 0.35, color="gold", alpha=0.10)
    axis.set_xticks(x)
    axis.set_xticklabels(
        [f"{index}\n{shape[1]}x{shape[2]}" for index, shape in enumerate(scale_schedule)],
        fontsize=8,
    )
    axis.set_xlabel("VAR scale index and latent resolution")
    axis.set_ylabel("UFID graph density")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "scale_density_curves.png", dpi=180)
    plt.close(fig)

    aucs = [metrics["per_scale"][str(index)]["auroc"] for index in range(num_scales)]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(x, aucs, marker="o")
    axis.axvspan(selected[0] - 0.35, selected[-1] + 0.35, color="gold", alpha=0.10)
    axis.set_xticks(x)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("VAR scale index")
    axis.set_ylabel("Per-scale AUROC")
    fig.tight_layout()
    fig.savefig(output_dir / "per_scale_auroc.png", dpi=180)
    plt.close(fig)

    names = ["final", "vote", "gate"]
    tpr = [metrics["methods"][name]["recall_tpr"] for name in names]
    fpr = [metrics["methods"][name]["false_positive_rate"] for name in names]
    width = 0.36
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.bar(np.arange(3) - width / 2, tpr, width, label="TPR")
    axis.bar(np.arange(3) + width / 2, fpr, width, label="FPR")
    axis.set_xticks(np.arange(3), names)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Rate")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fusion_comparison.png", dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score scale-wise UFID and evaluate final, vote, and gate rules."
    )
    parser.add_argument("--experiment_dir", type=Path, required=True)
    parser.add_argument("--clip_model", type=str, default="weights/clip-vit-large-patch14")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--calibration_quantile", type=float, default=0.95)
    parser.add_argument(
        "--start_scale_index",
        type=int,
        default=-1,
        help="First fused scale; -1 selects the second half (6 for the 13-scale 1M schedule)",
    )
    parser.add_argument(
        "--vote_fraction",
        type=float,
        default=0.5,
        help="Vote predicts backdoor when the abnormal-scale fraction is strictly larger",
    )
    parser.add_argument(
        "--gate_fraction",
        type=float,
        default=0.5,
        help="Gate requires a strictly larger abnormal fraction among selected intermediate scales",
    )
    parser.add_argument("--no_plots", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")
    if not 0.0 < args.calibration_quantile <= 1.0:
        raise ValueError("--calibration_quantile must be in (0, 1]")
    if not 0.0 <= args.vote_fraction < 1.0:
        raise ValueError("--vote_fraction must be in [0, 1)")
    if not 0.0 <= args.gate_fraction < 1.0:
        raise ValueError("--gate_fraction must be in [0, 1)")
    experiment_dir = args.experiment_dir
    manifest_path = experiment_dir / "manifest.jsonl"
    config_path = experiment_dir / "generation_config.json"
    if not manifest_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Expected manifest.jsonl and generation_config.json in {experiment_dir}"
        )
    generation_config = json.loads(config_path.read_text(encoding="utf-8"))
    scale_schedule = generation_config["scale_schedule"]
    num_scales = int(generation_config["num_scales"])
    if len(scale_schedule) != num_scales:
        raise ValueError("generation_config scale schedule is inconsistent")
    selected_scales = resolve_selected_scales(num_scales, args.start_scale_index)
    expected_variants = len(generation_config["phrases"]) + 1
    expected_repeats = int(generation_config["num_seed_repeats"])

    rows = read_jsonl(manifest_path)
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    calibration_rows = [row for row in rows if row["role"] == "calibration"]
    if not calibration_rows:
        raise ValueError("Manifest has no clean calibration trajectories")
    if any(int(row["label"]) != 0 for row in calibration_rows):
        raise ValueError("Calibration trajectories must all be clean (label 0)")
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    image_paths: set[Path] = set()
    for row in rows:
        paths = [experiment_dir / value for value in row["scale_image_paths"]]
        if len(paths) != num_scales:
            raise ValueError(
                f"{row['group_id']} variant {row['variant_index']} has {len(paths)} scales; "
                f"expected {num_scales}"
            )
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing scale image: {missing[0]}")
        row["_absolute_scale_paths"] = paths
        grouped[(row["group_id"], int(row["repeat"]))].append(row)
        image_paths.update(paths)

    for key, members in grouped.items():
        indices = sorted(int(row["variant_index"]) for row in members)
        if indices != list(range(expected_variants)):
            raise ValueError(
                f"Group {key} has variants {indices}; expected 0..{expected_variants - 1}"
            )
    repeat_counts: dict[str, int] = defaultdict(int)
    for group_id, _ in grouped:
        repeat_counts[group_id] += 1
    incomplete = {
        group_id: count
        for group_id, count in repeat_counts.items()
        if count != expected_repeats
    }
    if incomplete:
        raise ValueError(f"Incomplete repeat groups: {incomplete}")

    clip_path = Path(args.clip_model)
    scoring_config = {
        "clip_model": str(clip_path.resolve()) if clip_path.exists() else args.clip_model,
        "device": args.device,
        "batch_size": args.batch_size,
        "calibration_quantile": args.calibration_quantile,
        "selected_scales": selected_scales,
        "selected_scale_shapes": [scale_schedule[index] for index in selected_scales],
        "vote_fraction": args.vote_fraction,
        "gate_fraction": args.gate_fraction,
        "graph_density": "mean cosine similarity over all undirected image pairs at each scale",
    }
    write_json(experiment_dir / "scoring_config.json", scoring_config)
    embeddings = _encode_images(
        sorted(image_paths), args.clip_model, args.device, args.batch_size
    )

    repeat_scale_rows: list[dict] = []
    for (group_id, repeat), members in sorted(grouped.items()):
        members.sort(key=lambda row: int(row["variant_index"]))
        first = members[0]
        for scale_index, scale_shape in enumerate(scale_schedule):
            matrix = np.stack(
                [embeddings[row["_absolute_scale_paths"][scale_index]] for row in members]
            )
            density = graph_density(matrix)
            repeat_scale_rows.append(
                {
                    "group_id": group_id,
                    "sample_id": first["sample_id"],
                    "source_index": int(first["source_index"]),
                    "split": first["split"],
                    "label": int(first["label"]),
                    "role": first["role"],
                    "repeat": repeat,
                    "scale_index": scale_index,
                    "scale_shape": scale_shape,
                    "graph_density": density["graph_density"],
                    "pairwise_similarity_std": density["pairwise_similarity_std"],
                    "pairwise_similarity_min": density["pairwise_similarity_min"],
                    "pairwise_similarity_max": density["pairwise_similarity_max"],
                    "baseline_to_perturbed_mean": density[
                        "baseline_to_perturbed_mean"
                    ],
                    "similarity_matrix": density["similarity_matrix"],
                    "original_prompt": first["original_prompt"],
                }
            )

    grouped_scale: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in repeat_scale_rows:
        grouped_scale[(row["group_id"], row["scale_index"])].append(row)
    scale_rows: list[dict] = []
    for (group_id, scale_index), repeats in sorted(grouped_scale.items()):
        first = repeats[0]
        scale_rows.append(
            {
                "group_id": group_id,
                "sample_id": first["sample_id"],
                "source_index": first["source_index"],
                "split": first["split"],
                "label": first["label"],
                "role": first["role"],
                "scale_index": scale_index,
                "scale_shape": first["scale_shape"],
                "num_repeats": len(repeats),
                "graph_density": float(
                    np.mean([row["graph_density"] for row in repeats])
                ),
                "graph_density_repeat_std": float(
                    np.std([row["graph_density"] for row in repeats])
                ),
                "baseline_to_perturbed_mean": float(
                    np.mean([row["baseline_to_perturbed_mean"] for row in repeats])
                ),
                "original_prompt": first["original_prompt"],
            }
        )

    thresholds: dict[int, float] = {}
    for scale_index in range(num_scales):
        calibration = [
            row["graph_density"]
            for row in scale_rows
            if row["scale_index"] == scale_index and row["role"] == "calibration"
        ]
        thresholds[scale_index] = calibration_threshold(
            calibration, args.calibration_quantile
        )
    for row in scale_rows:
        row["threshold"] = thresholds[row["scale_index"]]
        row["abnormal"] = int(row["graph_density"] > row["threshold"])

    by_sample: dict[str, list[dict]] = defaultdict(list)
    for row in scale_rows:
        by_sample[row["group_id"]].append(row)
    sample_rows: list[dict] = []
    for group_id, sample_scales in sorted(by_sample.items()):
        sample_scales.sort(key=lambda row: row["scale_index"])
        if [row["scale_index"] for row in sample_scales] != list(range(num_scales)):
            raise ValueError(f"Sample {group_id} does not contain every scale")
        first = sample_scales[0]
        flags = [row["abnormal"] for row in sample_scales]
        fusion = fuse_scale_flags(
            flags,
            selected_scales,
            vote_fraction=args.vote_fraction,
            gate_fraction=args.gate_fraction,
        )
        final = sample_scales[-1]
        sample_rows.append(
            {
                "group_id": group_id,
                "sample_id": first["sample_id"],
                "source_index": first["source_index"],
                "split": first["split"],
                "label": first["label"],
                "role": first["role"],
                "original_prompt": first["original_prompt"],
                "final_score": final["graph_density"],
                "final_threshold": final["threshold"],
                "final_prediction": fusion["final_prediction"],
                "vote_score": fusion["vote_score"],
                "vote_prediction": fusion["vote_prediction"],
                "middle_vote_score": fusion["middle_vote_score"],
                "gate_prediction": fusion["gate_prediction"],
                "abnormal_scale_count": sum(flags[index] for index in selected_scales),
                "selected_scale_count": len(selected_scales),
                "abnormal_scales": [index for index, value in enumerate(flags) if value],
            }
        )

    test_rows = [row for row in sample_rows if row["role"] == "test"]
    labels = [row["label"] for row in test_rows]
    final_metrics = classification_metrics(
        labels,
        [row["final_score"] for row in test_rows],
        thresholds[num_scales - 1],
    )
    vote_metrics = classification_metrics(
        labels,
        [row["vote_score"] for row in test_rows],
        args.vote_fraction,
    )
    gate_metrics = binary_decision_metrics(
        labels, [row["gate_prediction"] for row in test_rows]
    )
    final_metrics["rule"] = "final scale graph density > final scale threshold"
    vote_metrics["rule"] = (
        f"fraction of abnormal selected scales > {args.vote_fraction}"
    )
    gate_metrics["rule"] = (
        "final scale abnormal AND fraction of abnormal selected intermediate "
        f"scales > {args.gate_fraction}"
    )

    per_scale = {}
    for scale_index in range(num_scales):
        current_test = [
            row
            for row in scale_rows
            if row["scale_index"] == scale_index and row["role"] == "test"
        ]
        current_metrics = classification_metrics(
            [row["label"] for row in current_test],
            [row["graph_density"] for row in current_test],
            thresholds[scale_index],
        )
        current_metrics.pop("roc_curve", None)
        current_metrics.update(
            {
                "scale_index": scale_index,
                "scale_shape": scale_schedule[scale_index],
                "selected_for_fusion": scale_index in selected_scales,
                "score_distributions": {
                    "clean_calibration": _distribution(
                        [
                            row["graph_density"]
                            for row in scale_rows
                            if row["scale_index"] == scale_index
                            and row["role"] == "calibration"
                        ]
                    ),
                    "clean_test": _distribution(
                        [
                            row["graph_density"]
                            for row in current_test
                            if row["label"] == 0
                        ]
                    ),
                    "backdoor_test": _distribution(
                        [
                            row["graph_density"]
                            for row in current_test
                            if row["label"] == 1
                        ]
                    ),
                },
            }
        )
        per_scale[str(scale_index)] = current_metrics

    metrics = {
        "method": "Scale-wise UFID adaptation for Infinity",
        "num_scales": num_scales,
        "scale_schedule": scale_schedule,
        "num_calibration_samples": generation_config["calibration_size"],
        "num_perturbations": len(generation_config["phrases"]),
        "num_seed_repeats": expected_repeats,
        "seed_mode": generation_config["seed_mode"],
        "fusion_configuration": {
            "selected_scales": selected_scales,
            "selected_scale_shapes": [scale_schedule[index] for index in selected_scales],
            "calibration_quantile": args.calibration_quantile,
            "vote_fraction": args.vote_fraction,
            "gate_fraction": args.gate_fraction,
        },
        "scale_thresholds": {str(key): value for key, value in thresholds.items()},
        "methods": {
            "final": final_metrics,
            "vote": vote_metrics,
            "gate": gate_metrics,
        },
        "per_scale": per_scale,
    }

    write_jsonl(experiment_dir / "repeat_scale_scores.jsonl", repeat_scale_rows)
    write_jsonl(experiment_dir / "scale_scores.jsonl", scale_rows)
    write_csv(experiment_dir / "scale_scores.csv", scale_rows)
    write_jsonl(experiment_dir / "sample_scores.jsonl", sample_rows)
    write_csv(experiment_dir / "sample_scores.csv", sample_rows)
    write_json(experiment_dir / "metrics.json", metrics)
    if not args.no_plots:
        _plot_results(scale_rows, metrics, scale_schedule, experiment_dir)

    printable = {
        "fusion_configuration": metrics["fusion_configuration"],
        "methods": {
            name: {key: value for key, value in result.items() if key != "roc_curve"}
            for name, result in metrics["methods"].items()
        },
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print(f"Saved scale-wise detection results to {experiment_dir}")


if __name__ == "__main__":
    main()
