"""Binary classification metrics for an imbalanced screening task.

All functions take `y_true` (0/1) and either hard predictions or scores in
[0, 1] for the positive class ("PNEUMONIA"). Undefined quantities are returned
as None rather than silently reported as zero: with a single-class input a
specificity of 0.0 would be a fabrication, while None says the value cannot be
computed.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional, Sequence

import numpy as np


def _as_arrays(y_true: Sequence[int], y_score: Sequence[float]):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).astype(float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score differ in length: {y_true.shape} vs {y_score.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    return y_true, y_score


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    return {
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> Optional[float]:
    """Area under the ROC curve, or None when only one class is present."""
    y_true, y_score = _as_arrays(y_true, y_score)
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score))


def binary_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    """Accuracy, sensitivity, specificity, precision, F1 and ROC AUC at `threshold`."""
    y_true, y_score = _as_arrays(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    counts = confusion_counts(y_true, y_pred)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    n = tp + fp + tn + fn
    positives = tp + fn
    negatives = tn + fp

    sensitivity = tp / positives if positives else None
    specificity = tn / negatives if negatives else None
    precision = tp / (tp + fp) if (tp + fp) else None
    if sensitivity is None or precision is None:
        f1 = None
    elif precision + sensitivity == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * sensitivity / (precision + sensitivity)

    return {
        "threshold": float(threshold),
        "n": n,
        "positives": positives,
        "negatives": negatives,
        "prevalence": positives / n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / n,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "roc_auc": roc_auc(y_true, y_score),
    }


def reliability_bins(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 15) -> List[Dict[str, float]]:
    """Equal-width reliability bins over [0, 1]."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    index = np.clip((y_prob * n_bins).astype(int), 0, n_bins - 1)
    bins: List[Dict[str, float]] = []
    for bin_index in range(n_bins):
        mask = index == bin_index
        count = int(mask.sum())
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        if count == 0:
            bins.append({"lower": lower, "upper": upper, "count": 0,
                         "mean_confidence": None, "fraction_positive": None, "gap": None})
            continue
        mean_confidence = float(y_prob[mask].mean())
        fraction_positive = float(y_true[mask].mean())
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "fraction_positive": fraction_positive,
                "gap": abs(fraction_positive - mean_confidence),
            }
        )
    return bins


def expected_calibration_error(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 15) -> float:
    """Weighted mean gap between confidence and observed frequency."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    total = y_true.size
    return float(sum((entry["count"] / total) * float(entry["gap"]) for entry in bins if entry["count"]))


def select_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    criterion: str = "youden",
) -> Dict[str, float]:
    """Pick a decision threshold on validation data only.

    `youden` maximises sensitivity + specificity - 1 (Youden's J). Ties are
    broken by accuracy, then by the threshold closest to 0.5, then by the higher
    threshold, so the result is reproducible.
    """
    y_true, y_score = _as_arrays(y_true, y_score)
    if criterion != "youden":
        raise ValueError(f"unknown criterion: {criterion!r}")
    if int((y_true == 1).sum()) == 0 or int((y_true == 0).sum()) == 0:
        raise ValueError("threshold selection needs both classes in the validation set")

    candidates = np.unique(np.round(y_score, 6))
    best = None
    for candidate in candidates:
        metrics = binary_metrics(y_true, y_score, float(candidate))
        j = float(metrics["sensitivity"]) + float(metrics["specificity"]) - 1.0
        key = (j, float(metrics["accuracy"]), -abs(float(candidate) - 0.5), float(candidate))
        if best is None or key > best[0]:
            best = (key, float(candidate), metrics, j)
    assert best is not None
    _, threshold, metrics, j = best
    return {
        "threshold": threshold,
        "youden_j": j,
        "sensitivity": float(metrics["sensitivity"]),
        "specificity": float(metrics["specificity"]),
        "accuracy": float(metrics["accuracy"]),
    }


def threshold_for_sensitivity(
    y_true: Sequence[int], y_score: Sequence[float], target: float = 0.95
) -> Optional[float]:
    """Highest threshold whose validation sensitivity still reaches `target`."""
    y_true, y_score = _as_arrays(y_true, y_score)
    if int((y_true == 1).sum()) == 0:
        return None
    best: Optional[float] = None
    for candidate in np.unique(np.round(y_score, 6)):
        metrics = binary_metrics(y_true, y_score, float(candidate))
        if metrics["sensitivity"] is not None and metrics["sensitivity"] >= target:
            if best is None or candidate > best:
                best = float(candidate)
    return best


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compute binary metrics from a scores .npz file.")
    parser.add_argument("--scores", required=True, help=".npz with arrays y_true and y_score")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-bins", type=int, default=15)
    args = parser.parse_args(argv)
    data = np.load(args.scores)
    y_true, y_score = data["y_true"], data["y_score"]
    report = binary_metrics(y_true, y_score, args.threshold)
    report["expected_calibration_error"] = expected_calibration_error(y_true, y_score, args.n_bins)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
