"""Download PlantVillage and materialise the split used by every experiment.

The public Kaggle mirror of PlantVillage is fetched over the plain HTTP API,
which needs no credentials::

    https://www.kaggle.com/api/v1/datasets/download/abdallahalidev/plantvillage-dataset

The archive (about 2.2 GB) holds three renderings of the same 38 classes:
``color``, ``grayscale`` and ``segmented`` (leaf cut out on a black field). The
split is defined over the ``color`` file names and the matching ``segmented``
files are extracted alongside, because the background-bias experiments need
both.

Only the files named in the split manifest are written to disk, which keeps the
working set small. Nothing from the archive is committed to the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from typing import Dict, List

from . import splits

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/abdallahalidev/plantvillage-dataset"
ARCHIVE_NAME = "plantvillage.zip"
ARCHIVE_PREFIX = "plantvillage dataset"
VARIANTS = ("color", "grayscale", "segmented")


def download(url: str, destination: str, force: bool = False) -> str:
    if os.path.isfile(destination) and not force:
        print(f"archive already present: {destination}")
        return destination
    os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
    partial = destination + ".part"
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1 << 20)
    os.replace(partial, destination)
    print(f"saved {os.path.getsize(destination) / 1e9:.2f} GB to {destination}")
    return destination


def _match_key(filename: str) -> str:
    """Stable join key between the ``color`` and ``segmented`` trees.

    Segmented files are named ``<uuid>___<source>_final_masked.jpg`` while the
    colour files are ``<uuid>___<source>.jpg``, so the UUID prefix is the part
    both trees share. A file without a ``___`` separator keeps its whole stem.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.split("___")[0]


def index_archive(archive: zipfile.ZipFile) -> Dict[str, Dict[str, List[str]]]:
    """``{variant: {class_name: [relative path inside the variant]}}``."""
    index: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for member in archive.namelist():
        parts = member.split("/")
        if len(parts) != 4 or parts[0] != ARCHIVE_PREFIX or parts[1] not in VARIANTS:
            continue
        index[parts[1]][parts[2]].append(f"{parts[2]}/{parts[3]}")
    return {variant: dict(classes) for variant, classes in index.items()}


def _safe_extract_target(destination: str, relative_member: str, mode: int) -> str:
    """Resolve a ZIP member beneath destination and reject traversal/symlinks."""
    if "\\" in relative_member or relative_member.startswith("/"):
        raise ValueError(f"unsafe path in PlantVillage archive: {relative_member!r}")
    parts = relative_member.split("/")
    if any(part in ("", ".", "..") for part in parts) or (parts and ":" in parts[0]):
        raise ValueError(f"unsafe path in PlantVillage archive: {relative_member!r}")
    if stat.S_ISLNK(mode):
        raise ValueError(f"symbolic links are not allowed in dataset archives: {relative_member!r}")
    root = os.path.realpath(destination)
    target = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath((root, target)) != root:
        raise ValueError(f"archive member escapes extraction directory: {relative_member!r}")
    return target


def extract_members(
    archive: zipfile.ZipFile,
    members: List[str],
    destination: str,
) -> int:
    written = 0
    for member in members:
        info = archive.getinfo(member)
        relative_member = member.split("/", 1)[1]
        target = _safe_extract_target(destination, relative_member, info.external_attr >> 16)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with archive.open(info) as source, open(target, "wb") as sink:
            shutil.copyfileobj(source, sink, length=1 << 20)
        written += 1
    return written


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw", help="where the archive and images go")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-cap", type=int, default=splits.SplitCaps.test_cap)
    parser.add_argument("--val-cap", type=int, default=splits.SplitCaps.val_cap)
    parser.add_argument("--train-cap", type=int, default=splits.SplitCaps.train_cap)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--url", default=DATASET_URL)
    args = parser.parse_args(argv)

    out = os.path.abspath(args.out)
    archive_path = download(args.url, os.path.join(out, ARCHIVE_NAME), args.force_download)

    caps = splits.SplitCaps(
        test_cap=args.test_cap, val_cap=args.val_cap, train_cap=args.train_cap
    )
    with zipfile.ZipFile(archive_path) as archive:
        index = index_archive(archive)
        counts = {
            variant: sum(len(files) for files in classes.values())
            for variant, classes in index.items()
        }
        per_class = {
            variant: {c: len(f) for c, f in classes.items()}
            for variant, classes in index.items()
        }
        print("archive inventory:", {k: f"{v} images" for k, v in counts.items()})

        records = splits.build_split(index["color"], seed=args.seed, caps=caps)
        splits.verify_split(records)

        # Segmented images carry a different suffix, so they are joined on the
        # shared UUID prefix rather than on the full file name.
        segmented_lookup = {
            (class_name, _match_key(path)): f"{ARCHIVE_PREFIX}/segmented/{path}"
            for class_name, paths in index["segmented"].items()
            for path in paths
        }
        color_members = []
        segmented_members = []
        for record in records:
            member = f"{ARCHIVE_PREFIX}/color/{record['path']}"
            if member in archive.NameToInfo:
                color_members.append(member)
            segmented = segmented_lookup.get(
                (record["class_name"], _match_key(record["path"]))
            )
            if segmented is not None:
                segmented_members.append(segmented)

        print(f"extracting {len(color_members)} colour images")
        extract_members(archive, color_members, os.path.join(out, "images"))
        print(f"extracting {len(segmented_members)} segmented images")
        extract_members(archive, segmented_members, os.path.join(out, "images"))

    manifest_path = os.path.join(out, "split_manifest.csv")
    splits.write_manifest(records, manifest_path)

    summary = splits.split_summary(records)
    report = {
        "source_url": args.url,
        "archive": os.path.relpath(archive_path),
        "seed": args.seed,
        "caps": {
            "test_fraction": caps.test_fraction,
            "val_fraction": caps.val_fraction,
            "test_cap": caps.test_cap,
            "val_cap": caps.val_cap,
            "train_cap": caps.train_cap,
        },
        "archive_totals": counts,
        "archive_classes": len(per_class["color"]),
        "archive_per_class": per_class["color"],
        "split_totals": {split: sum(v.values()) for split, v in summary.items()},
        "split_per_class": summary,
        "segmented_available_for_split": len(segmented_members),
        "colour_available_for_split": len(color_members),
        "manifest": os.path.relpath(manifest_path),
    }
    with open(os.path.join(out, "dataset_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    print(json.dumps({k: report[k] for k in ("split_totals", "archive_totals")}, indent=2))
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
