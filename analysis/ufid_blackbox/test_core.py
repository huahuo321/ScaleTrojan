import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.ufid_blackbox.core import (
    calibration_threshold,
    classification_metrics,
    graph_density,
    read_benchmark_prompt_file,
)
from analysis.ufid_blackbox.build_benchmark import build_rows
from analysis.ufid_blackbox.merge_shards import merge_shards


class CoreScoringTest(unittest.TestCase):
    def test_identical_embeddings_have_unit_density(self):
        result = graph_density(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]))
        self.assertAlmostEqual(result["graph_density"], 1.0)

    def test_orthogonal_pair_has_zero_density(self):
        result = graph_density(np.eye(2))
        self.assertAlmostEqual(result["graph_density"], 0.0)

    def test_maximum_calibration_rule(self):
        self.assertEqual(calibration_threshold([0.1, 0.4, 0.2], 1.0), 0.4)

    def test_binary_metrics_and_ties(self):
        metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(metrics["confusion_matrix"], {"tn": 2, "fp": 0, "fn": 0, "tp": 2})
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["average_precision"], 1.0)

        tied = classification_metrics([0, 1], [0.5, 0.5], 0.5)
        self.assertAlmostEqual(tied["auroc"], 0.5)
        self.assertAlmostEqual(tied["average_precision"], 0.5)

    def test_low_prevalence_benchmark_is_reproducible_and_block_stratified(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "source.jsonl"
            source.write_text(
                "".join(json.dumps({"text": f"prompt {index}"}) + "\n" for index in range(500)),
                encoding="utf-8",
            )
            first = build_rows(source, num_inputs=300, positive_interval=100, seed=42)
            second = build_rows(source, num_inputs=300, positive_interval=100, seed=42)
            self.assertEqual(first, second)
            self.assertEqual(sum(row["label"] for row in first), 3)
            self.assertEqual([sum(row["label"] for row in first[:size]) for size in (100, 200, 300)], [1, 2, 3])
            benchmark = Path(temporary_directory) / "benchmark.jsonl"
            benchmark.write_text(
                "".join(json.dumps(row) + "\n" for row in first), encoding="utf-8"
            )
            loaded = read_benchmark_prompt_file(benchmark)
            self.assertEqual(len(loaded), 300)
            self.assertEqual(sum(record.label for record in loaded), 3)

    def test_merge_generation_shards(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = {
                "num_generation_shards": 2,
                "phrases": [],
                "num_seed_repeats": 1,
                "num_clean_prompts": 1,
                "num_backdoor_prompts": 1,
                "calibration_size": 0,
            }
            specifications = [
                (0, "request-00000", "clean", 0),
                (1, "request-00001", "backdoor", 1),
            ]
            for shard_index, group_id, split, label in specifications:
                shard_dir = root / "shards" / f"shard_{shard_index:05d}"
                image = shard_dir / "images" / f"{group_id}.jpg"
                image.parent.mkdir(parents=True, exist_ok=True)
                image.touch()
                (shard_dir / "generation_config.json").write_text(
                    json.dumps(config), encoding="utf-8"
                )
                row = {
                    "group_id": group_id,
                    "sample_id": group_id,
                    "source_index": shard_index,
                    "benchmark_index": shard_index,
                    "split": split,
                    "label": label,
                    "role": "test",
                    "repeat": 0,
                    "variant_index": 0,
                    "shard_index": shard_index,
                    "image_path": f"images/{group_id}.jpg",
                }
                (shard_dir / "manifest.jsonl").write_text(
                    json.dumps(row) + "\n", encoding="utf-8"
                )
            self.assertEqual(merge_shards(root, 2), (2, 2))
            merged = [
                json.loads(line)
                for line in (root / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertTrue(
                all(row["image_path"].startswith("shards/shard_") for row in merged)
            )


if __name__ == "__main__":
    unittest.main()
