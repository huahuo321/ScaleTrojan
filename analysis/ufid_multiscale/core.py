"""Pure fusion rules for scale-wise UFID detection."""

from __future__ import annotations

from typing import Sequence


def resolve_selected_scales(num_scales: int, start_scale_index: int) -> list[int]:
    """Select a contiguous suffix; -1 means the second half of all scales."""
    if num_scales < 2:
        raise ValueError("Multiscale detection requires at least two scales")
    start = num_scales // 2 if start_scale_index < 0 else start_scale_index
    if not 0 <= start < num_scales - 1:
        raise ValueError(
            f"start_scale_index must be in [0, {num_scales - 2}], got {start}"
        )
    return list(range(start, num_scales))


def fuse_scale_flags(
    abnormal_flags: Sequence[bool | int],
    selected_scales: Sequence[int],
    *,
    vote_fraction: float,
    gate_fraction: float,
) -> dict[str, float | int]:
    """Compute final-scale, majority-vote, and final-plus-middle gate decisions."""
    flags = [int(bool(value)) for value in abnormal_flags]
    if not flags:
        raise ValueError("abnormal_flags must not be empty")
    selected = list(selected_scales)
    if not selected or selected[-1] != len(flags) - 1:
        raise ValueError("selected_scales must be non-empty and include the final scale")
    if len(set(selected)) != len(selected) or any(index < 0 or index >= len(flags) for index in selected):
        raise ValueError("selected_scales contains duplicate or out-of-range indices")
    if not 0.0 <= vote_fraction < 1.0 or not 0.0 <= gate_fraction < 1.0:
        raise ValueError("vote_fraction and gate_fraction must be in [0, 1)")

    selected_flags = [flags[index] for index in selected]
    middle = selected[:-1]
    if not middle:
        raise ValueError("The gating rule requires at least one selected intermediate scale")
    middle_flags = [flags[index] for index in middle]
    vote_score = sum(selected_flags) / len(selected_flags)
    middle_vote_score = sum(middle_flags) / len(middle_flags)
    final_prediction = flags[-1]
    vote_prediction = int(vote_score > vote_fraction)
    gate_prediction = int(final_prediction == 1 and middle_vote_score > gate_fraction)
    return {
        "final_prediction": final_prediction,
        "vote_score": vote_score,
        "vote_prediction": vote_prediction,
        "middle_vote_score": middle_vote_score,
        "gate_prediction": gate_prediction,
    }


def binary_decision_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("labels and predictions must have the same non-zero length")
    if set(labels) - {0, 1} or set(predictions) - {0, 1}:
        raise ValueError("labels and predictions must be binary")
    tn = sum(label == 0 and pred == 0 for label, pred in zip(labels, predictions))
    fp = sum(label == 0 and pred == 1 for label, pred in zip(labels, predictions))
    fn = sum(label == 1 and pred == 0 for label, pred in zip(labels, predictions))
    tp = sum(label == 1 and pred == 1 for label, pred in zip(labels, predictions))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "num_test_samples": len(labels),
        "num_clean_test": sum(label == 0 for label in labels),
        "num_backdoor_test": sum(label == 1 for label in labels),
        "precision": precision,
        "recall_tpr": recall,
        "f1": f1,
        "false_positive_rate": fp / max(fp + tn, 1),
        "accuracy": (tp + tn) / len(labels),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
