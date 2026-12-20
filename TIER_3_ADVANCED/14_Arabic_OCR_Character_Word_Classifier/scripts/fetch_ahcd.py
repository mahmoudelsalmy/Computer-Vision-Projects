"""Download and extract the Arabic Handwritten Characters Dataset (AHCD).

The Kaggle mirror used here needs no credentials:

    https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1

The archive (about 25 MB) contains the official 13,440-image training split and
3,360-image test split as 32x32 greyscale PNGs, plus CSV and MATLAB copies of
the same data. Only the PNG folders are extracted. The dataset is not committed;
run this script once per checkout.

Usage:
    python scripts/fetch_ahcd.py [--dest data/ahcd] [--force]
"""

from __future__ import annotations

import argparse
import collections
import io
import re
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1"
TRAIN_DIR = "Train Images 13440x32x32/train"
TEST_DIR = "Test Images 3360x32x32/test"
EXPECTED = {"train": 13440, "test": 3360}
NAME_PATTERN = re.compile(r"id_(\d+)_label_(\d+)\.png$", re.IGNORECASE)


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"saved {destination} ({size_mb:.1f} MB)")
    return destination


def _safe_target(destination: Path, member: str, mode: int) -> Path:
    """Resolve an archive member beneath destination and reject unsafe entries."""
    if "\\" in member or member.startswith("/"):
        raise ValueError(f"unsafe path in AHCD archive: {member!r}")
    parts = Path(member).parts
    if any(part in ("", ".", "..") for part in parts) or any(":" in part for part in parts):
        raise ValueError(f"unsafe path in AHCD archive: {member!r}")
    if stat.S_ISLNK(mode):
        raise ValueError(f"symbolic links are not allowed in AHCD archives: {member!r}")
    root = destination.resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"archive member escapes extraction directory: {member!r}")
    return target


def extract(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        members = [n for n in names if n.startswith(TRAIN_DIR + "/") or n.startswith(TEST_DIR + "/")]
        if not members:
            raise RuntimeError(
                "archive does not contain the expected PNG folders; found: "
                + ", ".join(sorted({n.split('/')[0] for n in names})[:6])
            )
        for member in members:
            info = bundle.getinfo(member)
            target = _safe_target(destination, member, info.external_attr >> 16)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as sink:
                sink.write(source.read())


def summarise(destination: Path) -> dict:
    summary = {}
    for split, relative in (("train", TRAIN_DIR), ("test", TEST_DIR)):
        folder = destination / relative
        files = sorted(folder.glob("*.png"))
        labels = collections.Counter()
        sizes = collections.Counter()
        for path in files:
            match = NAME_PATTERN.search(path.name)
            if match is None:
                raise RuntimeError(f"unexpected file name in dataset: {path.name}")
            labels[int(match.group(2))] += 1
            sizes[path.stat().st_size] += 1
        summary[split] = {
            "path": str(folder),
            "images": len(files),
            "classes": len(labels),
            "per_class_min": min(labels.values()) if labels else 0,
            "per_class_max": max(labels.values()) if labels else 0,
            "labels": sorted(labels),
        }
        print(
            f"{split}: {len(files)} images, {len(labels)} classes, "
            f"{min(labels.values()) if labels else 0}-{max(labels.values()) if labels else 0} images per class"
        )
        if len(files) != EXPECTED[split]:
            print(f"warning: expected {EXPECTED[split]} images in the {split} split")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the AHCD dataset")
    parser.add_argument("--dest", default=str(PROJECT_ROOT / "data" / "ahcd"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--force", action="store_true", help="re-download even if the data exists")
    args = parser.parse_args(argv)

    destination = Path(args.dest)
    train_folder = destination / TRAIN_DIR
    if train_folder.is_dir() and not args.force:
        print(f"dataset already present at {destination}")
        summarise(destination)
        return 0

    archive = destination / "ahcd1.zip"
    if not archive.is_file() or args.force:
        download(args.url, archive)
    extract(archive, destination)
    summary = summarise(destination)
    print(f"dataset ready at {destination}")
    print(f"splits: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
