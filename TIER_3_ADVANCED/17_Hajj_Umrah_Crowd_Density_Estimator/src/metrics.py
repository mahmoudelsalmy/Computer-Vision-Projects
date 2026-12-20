"""Counting error metrics.

Aggregate error over a crowd-counting test set is dominated by the densest
images, and a single mean absolute error hides the case that matters most: a
model can look respectable overall while collapsing on dense scenes. Every
report produced by this project therefore includes the error split by
ground-truth density band as well as the aggregate.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BANDS = (
    ("low (<100)", 0.0, 100.0),
    ("medium (100-500)", 100.0, 500.0),
    ("high (>=500)", 500.0, float("inf")),
)


def _as_arrays(pred, true) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError("predictions and ground truth must have the same length")
    if pred.size == 0:
        raise ValueError("no samples to evaluate")
    return pred, true


def count_metrics(pred, true) -> dict:
    """MAE, RMSE, Pearson r, mean bias and relative error for one split."""
    pred, true = _as_arrays(pred, true)
    errors = pred - true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    if pred.size > 1 and pred.std() > 0 and true.std() > 0:
        pearson = float(np.corrcoef(pred, true)[0, 1])
    else:
        pearson = float("nan")
    mean_true = float(true.mean())
    return {
        "n": int(pred.size),
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson,
        "mean_true": mean_true,
        "mean_pred": float(pred.mean()),
        "mean_bias": float(errors.mean()),
        "relative_mae": float(mae / mean_true) if mean_true > 0 else float("nan"),
        "max_abs_error": float(np.abs(errors).max()),
    }


def band_metrics(pred, true, bands=DEFAULT_BANDS) -> list[dict]:
    """Metrics computed separately inside each ground-truth count band."""
    pred, true = _as_arrays(pred, true)
    results = []
    for label, low, high in bands:
        mask = (true >= low) & (true < high)
        entry = {"band": label, "low": low, "high": high, "n": int(mask.sum())}
        if mask.any():
            entry.update(count_metrics(pred[mask], true[mask]))
        else:
            entry.update(
                {
                    "mae": float("nan"),
                    "rmse": float("nan"),
                    "pearson_r": float("nan"),
                    "mean_true": float("nan"),
                    "mean_pred": float("nan"),
                    "mean_bias": float("nan"),
                    "relative_mae": float("nan"),
                    "max_abs_error": float("nan"),
                }
            )
        results.append(entry)
    return results
