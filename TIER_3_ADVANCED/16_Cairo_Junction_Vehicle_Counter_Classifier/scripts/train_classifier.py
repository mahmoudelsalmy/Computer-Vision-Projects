"""Train the vehicle-type classifier from the hand-labelled crops.

Inputs (all committed):
  data/annotations/crop_labels.csv   ``index,label`` rows written by a human
  data/annotations/split.json        clip-level train/test split
  data/crops*/label_key.csv          ``index -> crop_id/clip/box`` mapping
                                     (produced by make_contact_sheet.py)

The crops themselves are not committed: ``scripts/extract_crops.py`` and
``scripts/make_contact_sheet.py`` regenerate them from the dataset.

Usage::

    python scripts/train_classifier.py
    python scripts/train_classifier.py --epochs 800 --l2 3e-3
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vehicle_counter.classifier import (  # noqa: E402
    CLASSES,
    PerspectiveModel,
    VehicleClassifier,
    extract_features,
    train_softmax,
)

FRAME_W, FRAME_H = 320, 240


def load_key(paths: List[Path]) -> Dict[str, Dict[str, str]]:
    key: Dict[str, Dict[str, str]] = {}
    for path in paths:
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key[row["index"]] = row
    return key


def load_labels(path: Path) -> Dict[str, str]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["index"]: row["label"] for row in csv.DictReader(handle)}


def collect_rows(
    key: Dict[str, Dict[str, str]],
    labels: Dict[str, str],
    split: Dict[str, List[str]],
    crop_dirs: List[Path],
    wanted: str,
) -> List[Dict[str, object]]:
    """Load the labelled crops of one split with their boxes and clip names."""
    rows: List[Dict[str, object]] = []
    for index, row in sorted(key.items(), key=lambda kv: int(kv[0])):
        label = labels.get(index)
        if label is None or label not in CLASSES:
            continue
        clip = row["clip"]
        if wanted == "train" and clip not in split["train_clips"]:
            continue
        if wanted == "test" and clip not in split["test_clips"]:
            continue
        crop = None
        for directory in crop_dirs:
            path = directory / f"{row['crop_id']}.png"
            if path.exists():
                crop = cv2.imread(str(path))
                if crop is not None:
                    break
        if crop is None:
            continue
        rows.append(
            {
                "crop": crop,
                "bbox": (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])),
                "label": label,
                "clip": clip,
            }
        )
    return rows


def features_from_rows(rows: List[Dict[str, object]], perspective) -> np.ndarray:
    if not rows:
        return np.zeros((0, 0))
    return np.vstack(
        [
            extract_features(
                row["crop"], row["bbox"], (FRAME_W, FRAME_H), perspective
            )
            for row in rows
        ]
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/annotations/crop_labels.csv")
    parser.add_argument("--split", default="data/annotations/split.json")
    parser.add_argument("--keys", nargs="+",
                        default=["data/crops/label_key.csv", "data/crops2/label_key.csv"])
    parser.add_argument("--crop-dirs", nargs="+", default=["data/crops", "data/crops2"])
    parser.add_argument("--model", default="models/vehicle_classifier.npz")
    parser.add_argument("--report", default="docs/results/classification_train.json")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-class-weights", dest="class_weights", action="store_false",
                        help="disable balanced class weights")
    args = parser.parse_args(argv)

    key = load_key([Path(p) for p in args.keys])
    labels = load_labels(Path(args.labels))
    split = json.loads(Path(args.split).read_text())
    crop_dirs = [Path(p) for p in args.crop_dirs]

    train_rows = collect_rows(key, labels, split, crop_dirs, "train")
    if not train_rows:
        print("error: no labelled training crops found", file=sys.stderr)
        return 1
    perspective = PerspectiveModel.fit([row["bbox"] for row in train_rows])
    features = features_from_rows(train_rows, perspective)
    targets = [row["label"] for row in train_rows]
    clips = [row["clip"] for row in train_rows]

    model, report = train_softmax(
        features, targets, CLASSES,
        epochs=args.epochs, learning_rate=args.learning_rate,
        l2=args.l2, seed=args.seed, class_weights=args.class_weights,
        perspective=perspective,
    )

    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    payload = {
        "model": str(model_path),
        "feature_version": model.feature_version,
        "features": "8x8 appearance (64) + 2x2x8 HOG (32) + geometry (4) = 100",
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "seed": args.seed,
            "class_weights": "balanced",
        },
        "train_samples": report.n_samples,
        "class_counts": report.class_counts,
        "train_accuracy": round(report.train_accuracy, 4),
        "final_loss": round(report.final_loss, 4),
        "train_clips": len({c for c in clips}),
        "perspective_model": {
            "width_intercept": round(perspective.width_intercept, 4),
            "width_slope": round(perspective.width_slope, 4),
            "height_intercept": round(perspective.height_intercept, 4),
            "height_slope": round(perspective.height_slope, 4),
        },
        "labels_source": str(args.labels),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"trained on {report.n_samples} crops from {len(set(clips))} clips")
    print(f"class counts     : {report.class_counts}")
    print(f"train accuracy   : {report.train_accuracy:.3f}")
    print(f"final loss       : {report.final_loss:.4f}")
    print(f"model            : {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
