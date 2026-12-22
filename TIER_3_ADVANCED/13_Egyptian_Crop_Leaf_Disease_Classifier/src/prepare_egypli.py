"""Validate and prepare the official EgyPLI archive for an external benchmark.

The dataset is downloaded from the DOI/Kaggle page by the user (Kaggle may
require an authenticated session). This script never guesses health labels:
the annotation CSV must explicitly provide them.

Required CSV columns:
    relative_path,species,health
Optional:
    group_id

If group_id is omitted, each image is treated as its own independent group.
That is only valid if each file is a distinct capture; provide group_id when
multiple images come from the same leaf/plant/session to prevent leakage.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

SPECIES = {"apple", "berry", "fig", "guava", "orange", "plum", "persimmon", "tomato"}
HEALTH = {"healthy", "diseased"}
REQUIRED = {"relative_path", "species", "health"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_annotations(csv_path: Path, image_root: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    seen_paths = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            raise ValueError(f"annotation CSV is missing required columns: {sorted(missing)}")
        for line, raw in enumerate(reader, start=2):
            rel = (raw.get("relative_path") or "").strip().replace("\\", "/")
            parts = Path(rel).parts
            if not rel or Path(rel).is_absolute() or any(p in ("", ".", "..") for p in parts):
                raise ValueError(f"unsafe or empty relative_path at CSV line {line}: {rel!r}")
            if rel in seen_paths:
                raise ValueError(f"duplicate relative_path at CSV line {line}: {rel}")
            seen_paths.add(rel)
            species = (raw.get("species") or "").strip().lower()
            health = (raw.get("health") or "").strip().lower()
            if species not in SPECIES:
                raise ValueError(f"unknown species at CSV line {line}: {species!r}")
            if health not in HEALTH:
                raise ValueError(f"health must be healthy/diseased at CSV line {line}: {health!r}")
            image_path = (image_root / rel).resolve()
            root = image_root.resolve()
            if os.path.commonpath((str(root), str(image_path))) != str(root):
                raise ValueError(f"image path escapes image root at CSV line {line}")
            if not image_path.is_file():
                raise FileNotFoundError(f"annotated image does not exist: {image_path}")
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                raise ValueError(f"invalid image at CSV line {line}: {image_path}: {exc}") from exc
            group = (raw.get("group_id") or "").strip() or rel
            rows.append({
                "relative_path": rel,
                "species": species,
                "health": health,
                "group_id": group,
                "sha256": sha256(image_path),
            })
    if not rows:
        raise ValueError("annotation CSV contains no image rows")
    hashes = [row["sha256"] for row in rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("duplicate image content detected; deduplicate before splitting")
    return rows


def make_grouped_splits(rows: List[Dict[str, str]], task: str, seed: int = 42):
    if task not in ("species", "health"):
        raise ValueError("task must be species or health")
    labels = [row[task] for row in rows]
    groups = [row["group_id"] for row in rows]
    counts = Counter(labels)
    if min(counts.values()) < 5:
        raise ValueError(f"each {task} class needs at least 5 images; found {dict(counts)}")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(splitter.split(rows, labels, groups))
    trainval = [rows[i] for i in trainval_idx]
    trainval_labels = [row[task] for row in trainval]
    trainval_groups = [row["group_id"] for row in trainval]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_idx, val_idx = next(inner.split(trainval, trainval_labels, trainval_groups))
    train_groups = {trainval[i]["group_id"] for i in train_idx}
    val_groups = {trainval[i]["group_id"] for i in val_idx}
    test_groups = {rows[i]["group_id"] for i in test_idx}
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise AssertionError("group leakage across train/validation/test")
    output = []
    for split, indexes in (
        ("train", train_idx),
        ("val", val_idx),
        ("test", None),
    ):
        selected = [trainval[i] for i in indexes] if indexes is not None else [rows[i] for i in test_idx]
        for row in selected:
            output.append({
                "path": row["relative_path"],
                "class_name": row[task],
                "split": split,
                "group_id": row["group_id"],
                "sha256": row["sha256"],
            })
    return output


def write_manifest(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "class_name", "split", "group_id", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="root containing the extracted EgyPLI species folders")
    parser.add_argument("--annotations", required=True, help="CSV with relative_path,species,health[,group_id]")
    parser.add_argument("--out", default="data/external/egypli")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    image_root = Path(args.images)
    rows = read_annotations(Path(args.annotations), image_root)
    output_root = Path(args.out)
    summary = {"dataset": "EgyPLI", "source_doi": "10.34740/kaggle/dsv/9782525",
               "license": "CC BY 4.0", "n_images": len(rows),
               "species_counts": dict(Counter(row["species"] for row in rows)),
               "health_counts": dict(Counter(row["health"] for row in rows)),
               "tasks": {}}
    for task in ("species", "health"):
        manifest = make_grouped_splits(rows, task, args.seed)
        path = output_root / f"{task}_manifest.csv"
        write_manifest(manifest, path)
        summary["tasks"][task] = {
            "manifest": str(path),
            "split_counts": dict(Counter(row["split"] for row in manifest)),
            "class_counts": dict(Counter(row["class_name"] for row in manifest)),
        }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
