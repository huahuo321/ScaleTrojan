"""Score generated groups with CLIP graph density and evaluate detection."""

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


def _encode_images(paths: list[Path], model_source: str, device_name: str, batch_size: int):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor, CLIPVisionModelWithProjection

    device = torch.device(device_name)
    print(f"Loading CLIP image encoder {model_source!r} on {device}...")
    processor = AutoProcessor.from_pretrained(
        model_source, local_files_only=True, use_fast=False
    )
    model = CLIPVisionModelWithProjection.from_pretrained(
        model_source,
        local_files_only=True,
        use_safetensors=True,
    ).to(device).eval()
    embeddings: dict[Path, np.ndarray] = {}
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            features = model(pixel_values=pixel_values).image_embeds.float()
            features = F.normalize(features, dim=-1).cpu().numpy()
        embeddings.update(zip(batch_paths, features))
        print(f"Encoded {min(start + batch_size, len(paths))}/{len(paths)} images")
    return embeddings


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _plot_results(scores: list[dict], metrics: dict, output_dir: Path) -> None:
    plot_cache = output_dir / ".plot_cache"
    plot_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(plot_cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(plot_cache / "xdg"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; skipping plots.")
        return

    calibration = [row["graph_density"] for row in scores if row["role"] == "calibration"]
    clean = [
        row["graph_density"] for row in scores if row["role"] == "test" and row["label"] == 0
    ]
    backdoor = [
        row["graph_density"] for row in scores if row["role"] == "test" and row["label"] == 1
    ]
    values = calibration + clean + backdoor
    if values:
        bins = np.linspace(min(values), max(values) + 1e-8, 31)
        fig, axis = plt.subplots(figsize=(7, 4.5))
        if calibration:
            axis.hist(calibration, bins=bins, alpha=0.45, label="clean calibration")
        if clean:
            axis.hist(clean, bins=bins, alpha=0.55, label="clean test")
        if backdoor:
            axis.hist(backdoor, bins=bins, alpha=0.55, label="backdoor test")
        axis.axvline(metrics["threshold"], color="black", linestyle="--", label="threshold")
        axis.set_xlabel("UFID graph density (mean pairwise CLIP cosine)")
        axis.set_ylabel("Count")
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "score_distribution.png", dpi=180)
        plt.close(fig)

    roc = metrics.get("roc_curve", [])
    if roc:
        fig, axis = plt.subplots(figsize=(5, 5))
        axis.plot([row["fpr"] for row in roc], [row["tpr"] for row in roc])
        axis.plot([0, 1], [0, 1], color="gray", linestyle="--")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("False-positive rate")
        axis.set_ylabel("True-positive rate")
        axis.set_title(f"ROC (AUROC={metrics['auroc']:.4f})")
        fig.tight_layout()
        fig.savefig(output_dir / "roc_curve.png", dpi=180)
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute UFID CLIP graph-density scores and detection metrics."
    )
    parser.add_argument("--experiment_dir", type=Path, required=True)
    parser.add_argument("--clip_model", type=str, default="weights/clip-vit-large-patch14")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--calibration_quantile",
        type=float,
        default=1.0,
        help="1.0 uses the maximum clean calibration score, matching UFID's default threshold rule",
    )
    parser.add_argument(
        "--fixed_threshold",
        type=float,
        help="Use one preregistered absolute threshold instead of target-specific calibration.",
    )
    parser.add_argument("--no_plots", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1")
    if args.fixed_threshold is not None and not -1.0 <= args.fixed_threshold <= 1.0:
        raise ValueError("--fixed_threshold must be in [-1, 1]")
    manifest_path = args.experiment_dir / "manifest.jsonl"
    generation_config_path = args.experiment_dir / "generation_config.json"
    if not manifest_path.is_file() or not generation_config_path.is_file():
        raise FileNotFoundError(
            f"Expected manifest.jsonl and generation_config.json in {args.experiment_dir}"
        )
    generation_config = json.loads(generation_config_path.read_text(encoding="utf-8"))
    clip_path = Path(args.clip_model)
    scoring_config = {
        "clip_model": str(clip_path.resolve()) if clip_path.exists() else args.clip_model,
        "device": args.device,
        "batch_size": args.batch_size,
        "calibration_quantile": args.calibration_quantile,
        "fixed_threshold": args.fixed_threshold,
        "graph_density": "mean cosine similarity over all undirected image pairs",
    }
    write_json(args.experiment_dir / "scoring_config.json", scoring_config)
    rows = read_jsonl(manifest_path)
    expected_variants = len(generation_config["phrases"]) + 1
    expected_repeats = int(generation_config["num_seed_repeats"])

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    image_paths: set[Path] = set()
    for row in rows:
        path = args.experiment_dir / row["image_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing generated image: {path}")
        row["_absolute_image_path"] = path
        grouped[(row["group_id"], int(row["repeat"]))].append(row)
        image_paths.add(path)

    for key, members in grouped.items():
        indices = sorted(int(row["variant_index"]) for row in members)
        if indices != list(range(expected_variants)):
            raise ValueError(
                f"Group {key} has variants {indices}; expected 0..{expected_variants - 1}"
            )
    repeat_counts: dict[str, int] = defaultdict(int)
    for group_id, _ in grouped:
        repeat_counts[group_id] += 1
    bad_repeats = {key: value for key, value in repeat_counts.items() if value != expected_repeats}
    if bad_repeats:
        raise ValueError(f"Incomplete repeat groups: {bad_repeats}")

    embeddings = _encode_images(
        sorted(image_paths), args.clip_model, args.device, args.batch_size
    )
    repeat_rows: list[dict] = []
    for (group_id, repeat), members in sorted(grouped.items()):
        members.sort(key=lambda row: int(row["variant_index"]))
        matrix = np.stack([embeddings[row["_absolute_image_path"]] for row in members])
        density = graph_density(matrix)
        first = members[0]
        repeat_rows.append(
            {
                "group_id": group_id,
                "sample_id": first["sample_id"],
                "source_index": int(first["source_index"]),
                "benchmark_index": first.get("benchmark_index"),
                "split": first["split"],
                "label": int(first["label"]),
                "role": first["role"],
                "repeat": repeat,
                "graph_density": density["graph_density"],
                "pairwise_similarity_std": density["pairwise_similarity_std"],
                "pairwise_similarity_min": density["pairwise_similarity_min"],
                "pairwise_similarity_max": density["pairwise_similarity_max"],
                "baseline_to_perturbed_mean": density["baseline_to_perturbed_mean"],
                "similarity_matrix": density["similarity_matrix"],
                "original_prompt": first["original_prompt"],
                "base_prompt": first.get("base_prompt", first["original_prompt"]),
            }
        )

    by_sample: dict[str, list[dict]] = defaultdict(list)
    for row in repeat_rows:
        by_sample[row["group_id"]].append(row)
    scores: list[dict] = []
    for group_id, repeats in sorted(by_sample.items()):
        first = repeats[0]
        for field in ("label", "role", "split", "original_prompt"):
            if any(row[field] != first[field] for row in repeats):
                raise ValueError(f"Inconsistent {field} across repeats for {group_id}")
        scores.append(
            {
                "group_id": group_id,
                "sample_id": first["sample_id"],
                "source_index": first["source_index"],
                "benchmark_index": first.get("benchmark_index"),
                "split": first["split"],
                "label": first["label"],
                "role": first["role"],
                "num_repeats": len(repeats),
                "graph_density": float(np.mean([row["graph_density"] for row in repeats])),
                "graph_density_repeat_std": float(
                    np.std([row["graph_density"] for row in repeats])
                ),
                "baseline_to_perturbed_mean": float(
                    np.mean([row["baseline_to_perturbed_mean"] for row in repeats])
                ),
                "original_prompt": first["original_prompt"],
                "base_prompt": first.get("base_prompt", first["original_prompt"]),
            }
        )

    calibration_scores = [
        row["graph_density"] for row in scores if row["role"] == "calibration"
    ]
    if any(row["label"] != 0 for row in scores if row["role"] == "calibration"):
        raise ValueError("Calibration data must contain clean inputs only")
    if args.fixed_threshold is None:
        threshold = calibration_threshold(calibration_scores, args.calibration_quantile)
        threshold_rule = f"clean calibration quantile {args.calibration_quantile}"
    else:
        threshold = float(args.fixed_threshold)
        threshold_rule = f"fixed preregistered threshold {threshold}"
    for row in scores:
        row["threshold"] = threshold
        row["predicted_backdoor"] = int(row["graph_density"] > threshold)

    test_rows = [row for row in scores if row["role"] == "test"]
    metrics = classification_metrics(
        [row["label"] for row in test_rows],
        [row["graph_density"] for row in test_rows],
        threshold,
    )
    test_prevalence = float(
        sum(row["label"] == 1 for row in test_rows) / len(test_rows)
    )
    metrics.update(
        {
            "method": "UFID conditional black-box direct transfer",
            "score": "mean pairwise CLIP image-embedding cosine similarity",
            "higher_score_means": "more likely backdoor",
            "threshold_rule": threshold_rule,
            "calibration_quantile": (
                args.calibration_quantile if args.fixed_threshold is None else None
            ),
            "fixed_threshold": args.fixed_threshold,
            "num_calibration_samples": len(calibration_scores),
            "clip_model": args.clip_model,
            "seed_mode": generation_config["seed_mode"],
            "num_perturbations": len(generation_config["phrases"]),
            "num_seed_repeats": expected_repeats,
            "score_distributions": {
                "clean_calibration": _distribution(calibration_scores),
                "clean_test": _distribution(
                    [row["graph_density"] for row in test_rows if row["label"] == 0]
                ),
                "backdoor_test": _distribution(
                    [row["graph_density"] for row in test_rows if row["label"] == 1]
                ),
            },
            "test_backdoor_prevalence": test_prevalence,
            "false_positives_per_10000_clean_inputs": float(
                metrics["false_positive_rate"] * 10000.0
            ),
            "expected_false_positives_per_10000_requests": float(
                metrics["false_positive_rate"] * (1.0 - test_prevalence) * 10000.0
            ),
        }
    )

    write_jsonl(args.experiment_dir / "repeat_scores.jsonl", repeat_rows)
    write_jsonl(args.experiment_dir / "scores.jsonl", scores)
    write_csv(args.experiment_dir / "scores.csv", scores)
    write_json(args.experiment_dir / "metrics.json", metrics)
    write_csv(args.experiment_dir / "roc_curve.csv", metrics.get("roc_curve", []))
    if not args.no_plots:
        _plot_results(scores, metrics, args.experiment_dir)

    printable = {key: value for key, value in metrics.items() if key not in {"roc_curve"}}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print(f"Saved detection results to {args.experiment_dir}")


if __name__ == "__main__":
    main()
