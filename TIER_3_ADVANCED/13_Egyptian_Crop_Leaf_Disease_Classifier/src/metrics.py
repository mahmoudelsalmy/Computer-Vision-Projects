"""Classification metrics computed from a confusion matrix.

Everything here is derived from one integer confusion matrix so the numbers in
the report, the per-class table and the plotted figure cannot drift apart.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int
) -> np.ndarray:
    """Row = true class, column = predicted class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= n_classes):
        raise ValueError("y_true holds a label outside range(n_classes)")
    if y_pred.size and (y_pred.min() < 0 or y_pred.max() >= n_classes):
        raise ValueError("y_pred holds a label outside range(n_classes)")
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def accuracy_from_confusion(matrix: np.ndarray) -> float:
    total = int(matrix.sum())
    if total == 0:
        raise ValueError("cannot compute accuracy on an empty confusion matrix")
    return float(np.trace(matrix) / total)


def per_class_scores(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    """Precision, recall, F1 and support for every class index.

    A class with no true and no predicted samples scores 0.0 for precision,
    recall and F1 rather than raising; callers that care check ``support``.
    """
    matrix = np.asarray(matrix, dtype=np.int64)
    tp = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / np.where(predicted > 0, predicted, 1.0), 0.0)
        recall = np.where(support > 0, tp / np.where(support > 0, support, 1.0), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2.0 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(np.int64),
    }


def summarise(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[str],
) -> Dict[str, object]:
    """Full evaluation of one prediction vector against one label vector."""
    n_classes = len(labels)
    matrix = confusion_matrix(y_true, y_pred, n_classes)
    scores = per_class_scores(matrix)
    return {
        "n_samples": int(matrix.sum()),
        "accuracy": accuracy_from_confusion(matrix),
        "macro_f1": float(scores["f1"].mean()),
        "macro_precision": float(scores["precision"].mean()),
        "macro_recall": float(scores["recall"].mean()),
        "weighted_f1": float(
            np.average(scores["f1"], weights=np.maximum(scores["support"], 1))
        ),
        "per_class": [
            {
                "label": labels[i],
                "precision": float(scores["precision"][i]),
                "recall": float(scores["recall"][i]),
                "f1": float(scores["f1"][i]),
                "support": int(scores["support"][i]),
            }
            for i in range(n_classes)
        ],
        "confusion": matrix,
    }


def top_confusions(matrix: np.ndarray, labels: Sequence[str], k: int = 10) -> List[Dict[str, object]]:
    """The ``k`` largest off-diagonal cells, as (true, predicted, count)."""
    matrix = np.asarray(matrix, dtype=np.int64)
    rows: List[Dict[str, object]] = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i == j or matrix[i, j] == 0:
                continue
            rows.append(
                {"true": labels[i], "predicted": labels[j], "count": int(matrix[i, j])}
            )
    rows.sort(key=lambda r: (-r["count"], r["true"], r["predicted"]))
    return rows[:k]
