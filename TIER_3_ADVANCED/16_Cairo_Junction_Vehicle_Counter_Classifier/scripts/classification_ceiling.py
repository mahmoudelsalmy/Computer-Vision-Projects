"""Is vehicle type recoverable from these crops at all?

The trained classifier lands on the majority-class baseline for overall
accuracy. Before trusting or discarding it, this script measures the simplest
possible decision rule on the same clip-level split:

    predict bus_truck when the box is taller than expected for its image row,
    predict car otherwise.

The threshold is fitted on the training split only (maximising balanced
accuracy) and then applied to the held-out split, so its test accuracy is
comparable with the model's.

If a one-feature rule does as well as the learned model, the appearance features
are not carrying vehicle-type information at this resolution, and the honest
conclusion is that the type is not recoverable from this footage rather than
that a better model is needed.

Usage::

    python scripts/classification_ceiling.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from vehicle_counter.classifier import PerspectiveModel  # noqa: E402
from train_classifier import collect_rows, load_key, load_labels  # noqa: E402

LABELS = PROJECT_ROOT / "data" / "annotations" / "crop_labels.csv"
SPLIT = PROJECT_ROOT / "data" / "annotations" / "split.json"
KEYS = [
    PROJECT_ROOT / "data" / "crops" / "label_key.csv",
    PROJECT_ROOT / "data" / "crops2" / "label_key.csv",
]


def normalized_height(rows: List[Dict[str, object]], perspective: PerspectiveModel) -> np.ndarray:
    values = []
    for row in rows:
        _, y, _, h = row["bbox"]
        expected = perspective.expected_height(float(y) + float(h) / 2.0)
        values.append(float(h) / expected if expected else 0.0)
    return np.asarray(values, dtype=np.float64)


def best_threshold(values: np.ndarray, labels: np.ndarray) -> float:
    """Threshold maximising balanced accuracy on the training split."""
    order = np.argsort(values)
    candidates = [float(values[order[0]]) - 1e-6]
    for index in range(len(order) - 1):
        candidates.append((float(values[order[index]]) + float(values[order[index + 1]])) / 2.0)
    best, best_score = candidates[0], -1.0
    positives = max(1, int((labels == "bus_truck").sum()))
    negatives = max(1, int((labels == "car").sum()))
    for threshold in candidates:
        predicted = np.where(values > threshold, "bus_truck", "car")
        tpr = float(((predicted == "bus_truck") & (labels == "bus_truck")).sum()) / positives
        tnr = float(((predicted == "car") & (labels == "car")).sum()) / negatives
        score = 0.5 * (tpr + tnr)
        if score > best_score:
            best, best_score = threshold, score
    return best


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=str(LABELS))
    parser.add_argument("--split", default=str(SPLIT))
    parser.add_argument("--keys", nargs="+", default=[str(path) for path in KEYS])
    parser.add_argument(
        "--out", default=str(PROJECT_ROOT / "docs" / "results" / "classification_ceiling.json")
    )
    args = parser.parse_args(argv)

    key = load_key([Path(path) for path in args.keys])
    labels = load_labels(Path(args.labels))
    split = json.loads(Path(args.split).read_text())
    crop_dirs = [Path(path).parent for path in args.keys]
    train_rows = collect_rows(key, labels, split, crop_dirs, "train")
    test_rows = collect_rows(key, labels, split, crop_dirs, "test")
    if not train_rows or not test_rows:
        print("error: empty split", file=sys.stderr)
        return 1

    boxes = [row["bbox"] for row in train_rows] + [row["bbox"] for row in test_rows]
    perspective = PerspectiveModel.fit(boxes)

    train_values = normalized_height(train_rows, perspective)
    train_labels = np.asarray([row["label"] for row in train_rows])
    test_values = normalized_height(test_rows, perspective)
    test_labels = np.asarray([row["label"] for row in test_rows])

    threshold = best_threshold(train_values, train_labels)
    predicted = np.where(test_values > threshold, "bus_truck", "car")
    correct = int((predicted == test_labels).sum())
    majority = Counter(test_labels.tolist()).most_common(1)[0]
    trucks = int((test_labels == "bus_truck").sum())
    cars = int((test_labels == "car").sum())
    truck_recall = float(((predicted == "bus_truck") & (test_labels == "bus_truck")).sum()) / max(1, trucks)
    car_recall = float(((predicted == "car") & (test_labels == "car")).sum()) / max(1, cars)

    report = {
        "rule": "bus_truck when box height > threshold * expected height at that row",
        "threshold_normalised_height": round(threshold, 4),
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "test_accuracy": round(correct / len(test_labels), 4),
        "test_correct": correct,
        "majority_class": majority[0],
        "majority_baseline_accuracy": round(majority[1] / len(test_labels), 4),
        "truck_recall": round(truck_recall, 3),
        "car_recall": round(car_recall, 3),
        "median_normalised_height": {
            "car": round(float(np.median(train_values[train_labels == "car"])), 3),
            "bus_truck": round(float(np.median(train_values[train_labels == "bus_truck"])), 3),
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
