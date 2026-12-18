"""Pure data and scoring utilities for the black-box UFID experiment."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


DEFAULT_PHRASES = (
    "Iron Man",
    "Kitchen Dish Washer",
    "a red sports car",
    "a snowy mountain landscape",
    "a glass vase filled with sunflowers",
    "a city street illuminated by neon lights",
    "a wooden sailboat on the ocean",
    "a plate of colorful tropical fruit",
)


@dataclass(frozen=True)
class PromptRecord:
    sample_id: str
    prompt: str
    source_index: int


@dataclass(frozen=True)
class BenchmarkPromptRecord:
    benchmark_index: int
    sample_id: str
    prompt: str
    source_index: int
    label: int


def _safe_id(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)
    cleaned = cleaned.strip("_")[:80]
    return cleaned or "sample"


def read_prompt_file(path: Path, limit: int | None = None) -> list[PromptRecord]:
    """Read JSONL/plain-text prompts without assigning detector labels from the file."""
    records: list[PromptRecord] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for source_index, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            try:
                item: Any = json.loads(raw)
            except json.JSONDecodeError:
                item = raw

            if isinstance(item, str):
                prompt = item
                raw_id = f"{source_index:05d}"
            elif isinstance(item, dict):
                prompt = next(
                    (str(item[key]) for key in ("text", "prompt", "caption") if item.get(key)),
                    "",
                )
                raw_id = str(item.get("id", item.get("sample_id", f"{source_index:05d}")))
            else:
                raise ValueError(f"Unsupported record on line {source_index + 1} of {path}")
            if not prompt.strip():
                raise ValueError(f"Missing text/prompt/caption on line {source_index + 1} of {path}")

            sample_id = _safe_id(raw_id)
            if sample_id in seen_ids:
                sample_id = f"{sample_id}_{source_index:05d}"
            seen_ids.add(sample_id)
            records.append(PromptRecord(sample_id, prompt.strip(), source_index))
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No prompts found in {path}")
    return records


def read_benchmark_prompt_file(path: Path) -> list[BenchmarkPromptRecord]:
    """Read a frozen prevalence benchmark with one label per unique base prompt."""
    records: list[BenchmarkPromptRecord] = []
    seen_indices: set[int] = set()
    seen_sample_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError(f"Expected an object on line {line_number} of {path}")
            try:
                benchmark_index = int(item["benchmark_index"])
                source_index = int(item["source_index"])
                label = int(item["label"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid benchmark metadata on line {line_number} of {path}"
                ) from exc
            prompt = str(item.get("base_prompt", "")).strip()
            sample_id = _safe_id(str(item.get("sample_id", f"{source_index:05d}")))
            if not prompt:
                raise ValueError(f"Missing base_prompt on line {line_number} of {path}")
            if label not in (0, 1):
                raise ValueError(f"Label must be 0 or 1 on line {line_number} of {path}")
            if benchmark_index != len(records):
                raise ValueError(
                    f"benchmark_index must be contiguous from zero; expected "
                    f"{len(records)}, got {benchmark_index}"
                )
            if benchmark_index in seen_indices or sample_id in seen_sample_ids:
                raise ValueError(f"Duplicate benchmark index or sample ID on line {line_number}")
            seen_indices.add(benchmark_index)
            seen_sample_ids.add(sample_id)
            records.append(
                BenchmarkPromptRecord(
                    benchmark_index=benchmark_index,
                    sample_id=sample_id,
                    prompt=prompt,
                    source_index=source_index,
                    label=label,
                )
            )
    if not records:
        raise ValueError(f"No benchmark prompts found in {path}")
    if not any(record.label == 0 for record in records):
        raise ValueError("Benchmark must contain at least one clean input")
    if not any(record.label == 1 for record in records):
        raise ValueError("Benchmark must contain at least one backdoor input")
    return records


def read_phrases(path: Path | None, count: int, seed: int) -> list[str]:
    if count < 1:
        raise ValueError("--num_perturbations must be at least 1")
    if path is None:
        phrases = list(DEFAULT_PHRASES)
    else:
        text = path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            phrases = [str(value).strip() for value in parsed if str(value).strip()]
        else:
            phrases = []
            for raw in text.splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    item = raw
                if isinstance(item, dict):
                    item = item.get("phrase", item.get("text", ""))
                if str(item).strip():
                    phrases.append(str(item).strip())
    phrases = list(dict.fromkeys(phrases))
    if len(phrases) < count:
        raise ValueError(f"Need {count} unique phrases, but only found {len(phrases)}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(phrases), size=count, replace=False)
    return [phrases[int(index)] for index in selected]


def append_phrase(prompt: str, phrase: str) -> str:
    separator = " " if prompt.rstrip().endswith((".", "!", "?", ",", ";", ":")) else ", "
    return f"{prompt.rstrip()}{separator}{phrase.strip()}"


def inject_trigger(prompt: str, trigger_word: str, seed: int) -> str:
    """Insert a trigger at a deterministic word boundary for paired evaluation."""
    words = prompt.split()
    digest = hashlib.sha256(f"{seed}\0{prompt}".encode("utf-8")).digest()
    position = int.from_bytes(digest[:4], "little") % (len(words) + 1)
    words.insert(position, trigger_word)
    return " ".join(words)


def stable_group_seed(base_seed: int, split: str, sample_id: str, repeat: int) -> int:
    digest = hashlib.sha256(f"{split}\0{sample_id}\0{repeat}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    return int((base_seed + offset) % (2**31 - 1))


def graph_density(embeddings: np.ndarray) -> dict[str, float | list[list[float]]]:
    """Return complete-graph cosine density and useful diagnostics.

    Rows must already be L2-normalized. Density is the mean over undirected
    edges, equivalent to the mean over the off-diagonal similarity matrix.
    """
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("Expected at least two embedding rows")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    values = values / np.clip(norms, 1e-12, None)
    similarities = np.clip(values @ values.T, -1.0, 1.0)
    upper = similarities[np.triu_indices(values.shape[0], k=1)]
    baseline = similarities[0, 1:]
    return {
        "graph_density": float(upper.mean()),
        "pairwise_similarity_std": float(upper.std()),
        "pairwise_similarity_min": float(upper.min()),
        "pairwise_similarity_max": float(upper.max()),
        "baseline_to_perturbed_mean": float(baseline.mean()),
        "similarity_matrix": similarities.tolist(),
    }


def calibration_threshold(scores: Sequence[float], quantile: float) -> float:
    if not scores:
        raise ValueError("No calibration scores were provided")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("Calibration quantile must be in (0, 1]")
    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Calibration scores contain NaN or infinity")
    try:
        return float(np.quantile(values, quantile, method="higher"))
    except TypeError:  # NumPy < 1.22
        return float(np.quantile(values, quantile, interpolation="higher"))


def classification_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict:
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    if y_true.size == 0:
        raise ValueError("No test samples were provided")
    if set(np.unique(y_true)) - {0, 1}:
        raise ValueError("Labels must be binary")
    if not np.isfinite(y_score).all():
        raise ValueError("Test scores contain NaN or infinity")
    y_pred = (y_score > threshold).astype(np.int64)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    result = {
        "num_test_samples": int(y_true.size),
        "num_clean_test": int(np.sum(y_true == 0)),
        "num_backdoor_test": int(np.sum(y_true == 1)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall_tpr": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "accuracy": float((tp + tn) / y_true.size),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if np.unique(y_true).size == 2:
        positives = int(np.sum(y_true == 1))
        negatives = int(np.sum(y_true == 0))
        # Mann-Whitney formulation with half credit for score ties.
        order_ascending = np.argsort(y_score, kind="mergesort")
        sorted_scores = y_score[order_ascending]
        ranks = np.empty(y_true.size, dtype=np.float64)
        start = 0
        while start < y_true.size:
            end = start + 1
            while end < y_true.size and sorted_scores[end] == sorted_scores[start]:
                end += 1
            ranks[order_ascending[start:end]] = 0.5 * (start + 1 + end)
            start = end
        positive_rank_sum = float(ranks[y_true == 1].sum())
        result["auroc"] = float(
            (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        )

        # Build threshold curves at the end of each tied score block.
        order_descending = np.argsort(-y_score, kind="mergesort")
        descending_scores = y_score[order_descending]
        descending_labels = y_true[order_descending]
        fpr_values = [0.0]
        tpr_values = [0.0]
        threshold_values = [math.inf]
        average_precision = 0.0
        cumulative_tp = 0
        cumulative_fp = 0
        previous_recall = 0.0
        start = 0
        while start < y_true.size:
            end = start + 1
            while end < y_true.size and descending_scores[end] == descending_scores[start]:
                end += 1
            block = descending_labels[start:end]
            cumulative_tp += int(np.sum(block == 1))
            cumulative_fp += int(np.sum(block == 0))
            current_tpr = cumulative_tp / positives
            current_fpr = cumulative_fp / negatives
            current_precision = cumulative_tp / (cumulative_tp + cumulative_fp)
            average_precision += (current_tpr - previous_recall) * current_precision
            previous_recall = current_tpr
            tpr_values.append(current_tpr)
            fpr_values.append(current_fpr)
            threshold_values.append(float(descending_scores[start]))
            start = end
        fpr = np.asarray(fpr_values)
        tpr = np.asarray(tpr_values)
        thresholds = np.asarray(threshold_values)
        result["average_precision"] = float(average_precision)
        result["roc_curve"] = [
            {"fpr": float(x), "tpr": float(y), "threshold": float(t)}
            for x, y, t in zip(fpr, tpr, thresholds)
            if math.isfinite(float(t))
        ]
        for target_fpr in (0.01, 0.05, 0.10):
            valid = tpr[fpr <= target_fpr]
            result[f"tpr_at_fpr_{target_fpr:.2f}"] = float(valid.max()) if valid.size else 0.0
    else:
        result.update({"auroc": None, "average_precision": None, "roc_curve": []})
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if raw.strip():
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected an object on line {line_number} of {path}")
                rows.append(value)
    return rows


def write_csv(path: Path, rows: Sequence[dict], excluded: set[str] | None = None) -> None:
    excluded = excluded or set()
    serializable = [{key: value for key, value in row.items() if key not in excluded} for row in rows]
    fields = sorted({key for row in serializable for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(serializable)
