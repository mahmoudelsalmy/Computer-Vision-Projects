"""Evaluate the trained classifier on the held-out clips.

Reports overall accuracy, per-class precision/recall/F1, the confusion matrix
and the majority-class baseline. The baseline matters here: cars dominate the
traffic, so an accuracy figure alone would flatter the model.

Usage::

    python scripts/evaluate_classification.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vehicle_counter.classifier import CLASSES, VehicleClassifier  # noqa: E402
from train_classifier import (  # noqa: E402
    collect_rows,
    features_from_rows,
    load_key,
    load_labels,
)


def classification_report(
    truth: List[str], predicted: List[str], classes=CLASSES
) -> Dict[str, object]:
    matrix = {t: {p: 0 for p in classes} for t in classes}
    for t, p in zip(truth, predicted):
        matrix[t][p] += 1
    per_class = {}
    for name in classes:
        tp = matrix[name][name]
        support = sum(matrix[name].values())
        predicted_count = sum(matrix[t][name] for t in classes)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[name] = {
            "support": support,
            "predicted": predicted_count,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }
    total = len(truth)
    correct = sum(1 for t, p in zip(truth, predicted) if t == p)
    majority = Counter(truth).most_common(1)[0] if truth else ("", 0)
    return {
        "samples": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct": correct,
        "majority_class": majority[0],
        "majority_baseline_accuracy": round(majority[1] / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/annotations/crop_labels.csv")
    parser.add_argument("--split", default="data/annotations/split.json")
    parser.add_argument("--keys", nargs="+",
                        default=["data/crops/label_key.csv", "data/crops2/label_key.csv"])
    parser.add_argument("--crop-dirs", nargs="+", default=["data/crops", "data/crops2"])
    parser.add_argument("--model", default="models/vehicle_classifier.npz")
    parser.add_argument("--out", default="docs/results/classification_metrics.json")
    args = parser.parse_args(argv)

    model = VehicleClassifier.load(args.model)
    key = load_key([Path(p) for p in args.keys])
    labels = load_labels(Path(args.labels))
    split = json.loads(Path(args.split).read_text())

    rows = collect_rows(key, labels, split, [Path(p) for p in args.crop_dirs], "test")
    if not rows:
        print("error: no labelled test crops found", file=sys.stderr)
        return 1
    features = features_from_rows(rows, model.perspective)
    truth = [row["label"] for row in rows]
    clips = [row["clip"] for row in rows]
    predicted = model.predict(features)
    report = classification_report(truth, predicted)
    report["test_clips"] = sorted(set(clips))
    report["model"] = args.model

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"test samples     : {report['samples']} from {len(set(clips))} held-out clips")
    print(f"accuracy         : {report['accuracy']:.3f}  "
          f"(majority baseline {report['majority_baseline_accuracy']:.3f} "
          f"= always '{report['majority_class']}')")
    print("per class        :")
    for name, stats in report["per_class"].items():
        print(f"  {name:<11} support={stats['support']:<3} "
              f"precision={stats['precision']:.2f} recall={stats['recall']:.2f} f1={stats['f1']:.2f}")
    print("confusion matrix (rows = truth, cols = predicted):")
    header = "  ".join(f"{c[:9]:>9}" for c in CLASSES)
    print(f"  {'':<11}{header}")
    for name in CLASSES:
        row = "  ".join(f"{report['confusion_matrix'][name][c]:>9}" for c in CLASSES)
        print(f"  {name:<11}{row}")
    print(f"metrics written  : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
