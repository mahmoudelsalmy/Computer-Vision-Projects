"""Train and evaluate the repository's MobileNetV3 baseline on an EgyPLI task.

Run after prepare_egypli.py has generated a manifest. Images remain in the
original extracted species-folder structure; pass that folder as --images.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import cnn, metrics


def _json_default(value):
    """Metrics summaries carry numpy arrays; JSON needs plain Python."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def read_manifest(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"path", "class_name", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"manifest must contain {sorted(required)} and at least one row")
    if any(row["split"] not in {"train", "val", "test"} for row in rows):
        raise ValueError("manifest contains an unsupported split name")
    if len({(row["path"], row["split"]) for row in rows}) != len(rows):
        raise ValueError("manifest contains duplicate path/split records")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--images", required=True, help="folder containing species subfolders")
    parser.add_argument("--task", choices=("species", "health"), required=True)
    parser.add_argument("--out", default="data/output/egypli")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="do not download/use ImageNet weights")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    rows = read_manifest(Path(args.manifest))
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    classes = sorted({row["class_name"] for row in rows})
    if len(classes) < 2 or not train_rows or not val_rows or not test_rows:
        raise ValueError("manifest must have at least two classes and non-empty train/val/test splits")
    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        missing = set(classes) - {row["class_name"] for row in split_rows}
        if missing:
            raise ValueError(f"{split_name} split is missing classes: {sorted(missing)}")

    class_to_index = {name: index for index, name in enumerate(classes)}
    out = Path(args.out) / args.task
    config = cnn.TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        max_seconds=args.max_seconds,
    )
    outcome = cnn.train(
        train_rows, val_rows, str(Path(args.images)), class_to_index, str(out),
        config=config, variant=".", resume=not args.no_resume,
        pretrained=not args.no_pretrained,
    )
    if not outcome.get("completed"):
        print(json.dumps({
            "task": args.task, "completed": False,
            "checkpoint": outcome.get("checkpoint"),
            "message": "Rerun the same command to resume training.",
        }, indent=2))
        return 0

    model, payload = cnn.load_checkpoint(str(out / "mobilenet_v3_small.pt"))
    y_true, y_pred = cnn.predict_records(
        model, test_rows, str(Path(args.images)), class_to_index,
        size=int(payload["size"]), variant=".", batch_size=args.batch_size,
    )
    scores = metrics.summarise(y_true, y_pred, classes)
    result = {
        "dataset": "EgyPLI",
        "source_doi": "10.34740/kaggle/dsv/9782525",
        "task": args.task,
        "classes": classes,
        "split_counts": {
            "train": len(train_rows), "val": len(val_rows), "test": len(test_rows)
        },
        "class_counts": {
            split: dict(Counter(row["class_name"] for row in subset))
            for split, subset in (("train", train_rows), ("val", val_rows), ("test", test_rows))
        },
        "model": "MobileNetV3-Small",
        "pretrained": not args.no_pretrained,
        "seed": args.seed,
        "test_metrics": scores,
        "checkpoint": str(out / "mobilenet_v3_small.pt"),
        "note": "Repository-measured result on the held-out EgyPLI split; not the paper's published score.",
    }
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "test_metrics.json"
    result_path.write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(result, indent=2, default=_json_default))
    print(f"Saved held-out metrics: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
