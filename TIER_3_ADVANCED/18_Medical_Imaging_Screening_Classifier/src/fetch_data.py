"""Dataset acquisition and inspection for the chest X-ray screening project.

Source: Chest X-Ray Images (Pneumonia), Khandaker et al., Cell 2020,
distributed on Kaggle as `paultimothymooney/chest-xray-pneumonia`. The authors'
Mendeley release (doi:10.17632/rscbjbr9sj) states the images are made available
for research use only, which is the term this project follows.
The download endpoint used here is the public Kaggle HTTP API and requires no
account, API token or data-use agreement.

Usage:
    python src/fetch_data.py --dest data/input
    python src/fetch_data.py --dest data/input --inspect

The archive is never committed to the repository (see .gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import zipfile
from pathlib import PurePosixPath
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia"
)
ARCHIVE_NAME = "chest-xray-pneumonia.zip"
ARCHIVE_ROOT = "chest_xray/chest_xray"  # path prefix inside the archive
SPLITS = ("train", "val", "test")
CLASSES = ("NORMAL", "PNEUMONIA")
EXPECTED_COUNTS = {
    "train": {"NORMAL": 1341, "PNEUMONIA": 3875},
    "val": {"NORMAL": 8, "PNEUMONIA": 8},
    "test": {"NORMAL": 234, "PNEUMONIA": 390},
}


def download(url: str = DATASET_URL, dest_zip: str = ARCHIVE_NAME) -> str:
    """Stream the archive to disk. No credentials are sent."""
    import urllib.request

    os.makedirs(os.path.dirname(os.path.abspath(dest_zip)) or ".", exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    total = 0
    with urllib.request.urlopen(request, timeout=120) as response, open(dest_zip, "wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            total += len(chunk)
    print(f"downloaded {total / 1e9:.2f} GB to {dest_zip}")
    return dest_zip


def _safe_archive_target(destination: str, member: str, mode: int) -> str:
    """Resolve a ZIP member beneath destination; reject traversal and symlinks."""
    name = member.replace("\\", "/")
    relative = PurePosixPath(name)
    if (
        "\\" in member
        or relative.is_absolute()
        or any(part in ("", ".", "..") for part in relative.parts)
        or any(":" in part for part in relative.parts)
    ):
        raise ValueError(f"unsafe path in dataset archive: {member!r}")
    if stat.S_ISLNK(mode):
        raise ValueError(f"symbolic links are not allowed in dataset archives: {member!r}")

    root = os.path.realpath(destination)
    target = os.path.realpath(os.path.join(root, *relative.parts))
    if os.path.commonpath((root, target)) != root:
        raise ValueError(f"archive member escapes extraction directory: {member!r}")
    return target


def extract(archive: str, dest: str) -> str:
    """Extract the inner image tree as <dest>/chest_xray/{train,val,test}/<class>.

    The archive nests the payload twice (`chest_xray/chest_xray/...`) and carries
    macOS metadata folders next to it; only the image tree is written out.
    """
    import shutil

    prefix = ARCHIVE_ROOT + "/"          # chest_xray/chest_xray/
    strip = "chest_xray/"                # drop the outer level
    root = os.path.join(dest, "chest_xray")
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            relative = info.filename[len(strip):]
            mode = info.external_attr >> 16
            target = _safe_archive_target(dest, relative, mode)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as source, open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)
            written += 1
    print(f"extracted {written} files under {root}")
    return root


def _image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(
        name
        for name in os.listdir(directory)
        if not name.startswith(".") and name.lower().endswith((".jpeg", ".jpg", ".png"))
    )


def verify(root: str) -> Dict[str, Dict[str, int]]:
    """Check the extracted tree against the published per-split class counts."""
    counts: Dict[str, Dict[str, int]] = {}
    problems: List[str] = []
    for split in SPLITS:
        counts[split] = {}
        for label in CLASSES:
            found = len(_image_files(os.path.join(root, split, label)))
            counts[split][label] = found
            expected = EXPECTED_COUNTS[split][label]
            if found != expected:
                problems.append(f"{split}/{label}: found {found}, expected {expected}")
    if problems:
        raise SystemExit("dataset verification failed:\n  " + "\n  ".join(problems))
    print("dataset verified:", json.dumps(counts))
    return counts


def inspect(root: str) -> Dict[str, object]:
    """Report what the dataset actually contains.

    Counts, inferred patient/study groups, image properties and byte-identical
    duplicates. Nothing here is assumed; every number is measured on disk.
    """
    from PIL import Image

    rows: List[Tuple[str, str, str]] = []
    hidden: List[str] = []
    for split in SPLITS:
        for label in CLASSES:
            directory = os.path.join(root, split, label)
            for name in sorted(os.listdir(directory)):
                if name.startswith("."):
                    hidden.append(f"{split}/{label}/{name}")
                    continue
                rows.append((split, label, name))

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from splits import group_key_for_filename  # local import to avoid a cycle

    counts = Counter((split, label) for split, label, _ in rows)
    groups: Dict[str, set] = defaultdict(set)
    images_per_group: Counter = Counter()
    fallback = 0
    for split, label, name in rows:
        key, inferred = group_key_for_filename(name)
        fallback += 0 if inferred else 1
        groups[key].add(split)
        images_per_group[(label, key)] += 1

    widths, heights, modes = [], [], Counter()
    for split, label, name in rows:
        with Image.open(os.path.join(root, split, label, name)) as image:
            widths.append(image.size[0])
            heights.append(image.size[1])
            modes[image.mode] += 1

    digests: Dict[str, List[str]] = defaultdict(list)
    for split, label, name in rows:
        with open(os.path.join(root, split, label, name), "rb") as handle:
            digests[hashlib.md5(handle.read()).hexdigest()].append(f"{split}/{label}/{name}")
    duplicates = {key: value for key, value in digests.items() if len(value) > 1}

    per_class_group_sizes = {}
    for label in CLASSES:
        sizes = sorted(n for (cls, _), n in images_per_group.items() if cls == label)
        per_class_group_sizes[label] = {
            "groups": len(sizes),
            "images": sum(sizes),
            "min": min(sizes),
            "median": sizes[len(sizes) // 2],
            "max": max(sizes),
            "images_in_single_image_groups": sum(1 for n in sizes if n == 1),
        }

    report = {
        "data_root": root,
        "images": len(rows),
        "counts": {f"{split}/{label}": counts[(split, label)] for split in SPLITS for label in CLASSES},
        "system_files_ignored": hidden,
        "inferred_groups": len(groups),
        "files_without_group_pattern": fallback,
        "groups_spanning_more_than_one_shipped_split": sum(
            1 for value in groups.values() if len(value) > 1
        ),
        "images_per_group_by_class": per_class_group_sizes,
        "image_mode_counts": dict(modes),
        "image_width": {"min": min(widths), "median": sorted(widths)[len(widths) // 2], "max": max(widths)},
        "image_height": {"min": min(heights), "median": sorted(heights)[len(heights) // 2], "max": max(heights)},
        "byte_identical_duplicate_groups": len(duplicates),
        "images_in_duplicate_groups": sum(len(value) for value in duplicates.values()),
        "duplicate_groups_spanning_shipped_splits": sum(
            1 for value in duplicates.values() if len({entry.split("/")[0] for entry in value}) > 1
        ),
        "example_duplicate_groups": list(duplicates.values())[:5],
    }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default="data/input", help="directory that will hold chest_xray/ (default: data/input)")
    parser.add_argument("--archive", default=None, help="where to keep the downloaded zip (default: <dest>/<archive name>)")
    parser.add_argument("--url", default=DATASET_URL)
    parser.add_argument("--force", action="store_true", help="re-download even if the tree is already present")
    parser.add_argument("--inspect", action="store_true", help="print a measured dataset report as JSON")
    parser.add_argument("--report", default=None, help="write the inspection report to this JSON path")
    args = parser.parse_args(argv)

    root = os.path.join(args.dest, "chest_xray")
    if args.force or not os.path.isdir(os.path.join(root, "train")):
        archive = args.archive or os.path.join(args.dest, ARCHIVE_NAME)
        download(args.url, archive)
        extract(archive, args.dest)
    else:
        print(f"dataset already present at {root}")
    verify(root)

    if args.inspect:
        report = inspect(root)
        text = json.dumps(report, indent=2)
        print(text)
        if args.report:
            os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
            with open(args.report, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
