import unittest

from analysis.ufid_multiscale.core import (
    binary_decision_metrics,
    fuse_scale_flags,
    resolve_selected_scales,
)


class MultiscaleFusionTest(unittest.TestCase):
    def test_default_suffix_uses_second_half(self):
        self.assertEqual(resolve_selected_scales(13, -1), list(range(6, 13)))

    def test_vote_and_gate(self):
        selected = list(range(6, 13))
        flags = [0] * 6 + [1, 1, 1, 1, 0, 0, 1]
        result = fuse_scale_flags(
            flags, selected, vote_fraction=0.5, gate_fraction=0.5
        )
        self.assertEqual(result["vote_prediction"], 1)
        self.assertEqual(result["gate_prediction"], 1)

        flags[-1] = 0
        result = fuse_scale_flags(
            flags, selected, vote_fraction=0.5, gate_fraction=0.5
        )
        self.assertEqual(result["vote_prediction"], 1)
        self.assertEqual(result["gate_prediction"], 0)

    def test_binary_metrics(self):
        metrics = binary_decision_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(metrics["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 0, "tp": 2})
        self.assertAlmostEqual(metrics["recall_tpr"], 1.0)
        self.assertAlmostEqual(metrics["false_positive_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
