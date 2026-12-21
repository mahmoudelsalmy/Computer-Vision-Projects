"""Deterministic stratified train / validation / test splitting.

The split is computed once and written to a CSV manifest on disk. Every later
stage (feature extraction, classical baseline, CNN training, evaluation) reads
that manifest, so a run can be reproduced exactly from the manifest file alone.

Design notes
------------
* Ordering inside a class is randomised with a seed derived from the global
  seed and a CRC32 of the class name. Python's built-in ``hash`` is salted per
  process and therefore unusable for reproducible work.
* The three splits are disjoint by construction: the shuffled pool is sliced
  into consecutive blocks.
* The training block is capped. When a class holds more images than the cap,
  only the first ``train_cap`` images of the shuffled pool are used. Those
  unused images stay out of the run entirely, so they can never leak into
  validation or test.
"""

from __future__ import annotations

import csv
import os
import random
import zlib
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Sequence, Tuple

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")
IMAGE_SUFFIXES: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)

MANIFEST_FIELDS: Tuple[str, ...] = ("class_name", "split", "path")


class EmptyDatasetError(ValueError):
    """Raised when a class directory tree contains no usable images."""


@dataclass(frozen=True)
class SplitCaps:
    """Per-class split sizes.

    Fractions decide the split for small classes; the caps bound the split for
    large ones, which keeps CPU training affordable.
    """

    test_fraction: float = 0.15
    val_fraction: float = 0.15
    test_cap: int = 80
    val_cap: int = 40
    train_cap: int = 100

    def validate(self) -> None:
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be in (0, 1)")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in (0, 1)")
        if self.test_fraction + self.val_fraction >= 1.0:
            raise ValueError("test_fraction + val_fraction must stay below 1")
        for name in ("test_cap", "val_cap", "train_cap"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


def _stable_seed(seed: int, class_name: str) -> int:
    """Process-independent seed for one class."""
    return (int(seed) * 1_000_003 + zlib.crc32(class_name.encode("utf-8"))) & 0xFFFFFFFF


def scan_class_dirs(root: str) -> Tuple[Dict[str, List[str]], List[str]]:
    """Index an ImageFolder-style directory.

    Returns ``(classes, skipped)`` where ``classes`` maps a class name to its
    sorted image paths relative to ``root`` (POSIX separators) and ``skipped``
    lists sub-directories that held no image file at all. Empty class
    directories are reported rather than silently dropped, and a tree with no
    usable image raises :class:`EmptyDatasetError`.
    """
    if not os.path.isdir(root):
        raise EmptyDatasetError(f"dataset directory does not exist: {root}")

    classes: Dict[str, List[str]] = {}
    skipped: List[str] = []
    for name in sorted(os.listdir(root)):
        class_dir = os.path.join(root, name)
        if not os.path.isdir(class_dir):
            continue
        files = [
            f"{name}/{entry}"
            for entry in sorted(os.listdir(class_dir))
            if entry.lower().endswith(IMAGE_SUFFIXES)
            and os.path.isfile(os.path.join(class_dir, entry))
        ]
        if not files:
            skipped.append(name)
            continue
        classes[name] = files

    if not classes:
        raise EmptyDatasetError(f"no image files found under: {root}")
    return classes, skipped


def split_counts(n_available: int, caps: SplitCaps) -> Tuple[int, int, int]:
    """Return ``(n_train, n_val, n_test)`` for a class holding ``n_available`` images."""
    if n_available < 3:
        raise ValueError(
            f"a class needs at least 3 images to be split, got {n_available}"
        )
    n_test = min(caps.test_cap, max(1, round(n_available * caps.test_fraction)))
    n_val = min(caps.val_cap, max(1, round(n_available * caps.val_fraction)))
    # Leave at least one image for training.
    while n_test + n_val > n_available - 1:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:  # pragma: no cover - only reachable for n_available == 2
            break
    n_train = min(caps.train_cap, n_available - n_test - n_val)
    return n_train, n_val, n_test


def build_split(
    classes: Dict[str, Sequence[str]],
    seed: int = 42,
    caps: SplitCaps | None = None,
) -> List[Dict[str, str]]:
    """Build a stratified, deterministic manifest from an index."""
    caps = caps or SplitCaps()
    caps.validate()
    if not classes:
        raise EmptyDatasetError("cannot build a split from an empty index")

    records: List[Dict[str, str]] = []
    for class_name in sorted(classes):
        pool = sorted(classes[class_name])
        rng = random.Random(_stable_seed(seed, class_name))
        rng.shuffle(pool)
        n_train, n_val, n_test = split_counts(len(pool), caps)

        blocks = {
            "test": pool[:n_test],
            "val": pool[n_test : n_test + n_val],
            "train": pool[n_test + n_val : n_test + n_val + n_train],
        }
        for split in SPLIT_NAMES:
            for path in blocks[split]:
                records.append(
                    {"class_name": class_name, "split": split, "path": path}
                )
    return records


def verify_split(records: Sequence[Dict[str, str]]) -> None:
    """Check disjointness and that every class appears in every split."""
    seen: Dict[str, str] = {}
    for row in records:
        path = row["path"]
        if path in seen and seen[path] != row["split"]:
            raise AssertionError(f"{path} appears in both {seen[path]} and {row['split']}")
        seen[path] = row["split"]

    classes = {row["class_name"] for row in records}
    for split in SPLIT_NAMES:
        present = {row["class_name"] for row in records if row["split"] == split}
        missing = classes - present
        if missing:
            raise AssertionError(
                f"classes missing from the {split} split: {sorted(missing)[:5]}"
            )


def write_manifest(records: Iterable[Dict[str, str]], path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDS))
        writer.writeheader()
        for row in records:
            writer.writerow({field: row[field] for field in MANIFEST_FIELDS})


def read_manifest(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"manifest not found: {path}")
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = set(MANIFEST_FIELDS)
    if rows and not expected.issubset(rows[0]):
        raise ValueError(f"manifest {path} is missing columns {sorted(expected - set(rows[0]))}")
    if not rows:
        raise ValueError(f"manifest {path} is empty")
    return rows


def split_summary(records: Sequence[Dict[str, str]]) -> Dict[str, Dict[str, int]]:
    """Counts per split and class, e.g. ``{"train": {"Tomato___healthy": 160}}``."""
    summary: Dict[str, Dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    for row in records:
        bucket = summary[row["split"]]
        bucket[row["class_name"]] = bucket.get(row["class_name"], 0) + 1
    return summary
