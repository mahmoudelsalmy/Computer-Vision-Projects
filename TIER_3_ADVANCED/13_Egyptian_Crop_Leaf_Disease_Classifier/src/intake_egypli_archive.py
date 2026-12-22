"""Build a leakage-aware manifest from the official EgyPLI archive.

The release (Kaggle DOI 10.34740/kaggle/dsv/9782525, CC BY 4.0) ships 3,588 JPGs as

    <root>/<Species>/IMG_YYYYMMDD_HHMMSS[_n].jpg

What the release gives us, and what it does not:

* Species is the folder name. That is the author's label and is used as-is.
* Health is not in the release. The paper says the images cover healthy and
  diseased leaves, but no per-image health label is shipped, so this script
  never invents one. ``--task species`` is the only task it can prepare.
* There is no plant or capture identifier. The filename timestamp is the only
  capture information available, so one group is defined per species and
  capture minute: images shot in the same minute are the same session, and a
  group never crosses train, validation and test.

Grouping on the minute rather than the whole day matters: the four capture days
in the release would give only nine species-day groups, which cannot support a
three-way split. Per-minute sessions give 126 groups, 7 to 21 per species.

Usage:
    python -m src.intake_egypli_archive --root data/egypli/New_data \
        --out data/output/egypli --seed 42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

TIMESTAMP = re.compile(r"IMG_(\d{8})_(\d{6})")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MIN_SPLIT_SHARE = 0.12


def parse_capture(name: str) -> str:
    """Return the capture minute key ``YYYYMMDD-HHMM`` from an EgyPLI filename."""
    match = TIMESTAMP.search(name)
    if not match:
        raise ValueError(f"filename has no capture timestamp: {name}")
    return f"{match.group(1)}-{match.group(2)[:4]}"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_of(path: Path) -> int:
    """64-bit difference hash; near-duplicate detection without extra dependencies."""
    with Image.open(path) as image:
        small = image.convert("L").resize((9, 8), Image.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def discover(root: Path) -> List[Dict[str, object]]:
    if not root.is_dir():
        raise FileNotFoundError(f"archive root does not exist: {root}")
    rows: List[Dict[str, object]] = []
    for species_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image_path in sorted(species_dir.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                mode = image.mode
            rows.append(
                {
                    "path": image_path,
                    "relative_path": str(image_path.relative_to(root)),
                    "species": species_dir.name,
                    "group_id": f"{species_dir.name}:{parse_capture(image_path.name)}",
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "sha256": sha256_of(image_path),
                    "dhash": dhash_of(image_path),
                }
            )
    if not rows:
        raise ValueError(f"no images found under {root}")
    return rows


def assign_splits(rows: List[Dict[str, object]], seed: int) -> None:
    """Assign whole groups to train/val/test, stratified by species."""
    by_species: Dict[str, Dict[str, List[Dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_species[str(row["species"])][str(row["group_id"])].append(row)

    rng = random.Random(seed)
    for species in sorted(by_species):
        groups = sorted(by_species[species])
        if len(groups) < 3:
            raise ValueError(f"species {species!r} has {len(groups)} capture groups; a grouped three-way split needs at least three")
        rng.shuffle(groups)
        total = sum(len(by_species[species][g]) for g in groups)
        val_target = max(1, round(total * MIN_SPLIT_SHARE))
        test_target = max(1, round(total * MIN_SPLIT_SHARE))
        counts = {"train": 0, "val": 0, "test": 0}
        # Reserve one group each for val and test so every species is represented.
        reserved = {"val": [groups.pop()], "test": [groups.pop()]}
        counts["val"] = len(by_species[species][reserved["val"][0]])
        counts["test"] = len(by_species[species][reserved["test"][0]])
        for group in groups:
            size = len(by_species[species][group])
            if counts["val"] < val_target and counts["test"] >= test_target:
                reserved["val"].append(group)
                counts["val"] += size
            elif counts["test"] < test_target:
                reserved["test"].append(group)
                counts["test"] += size
            else:
                reserved.setdefault("train", []).append(group)
                counts["train"] += size
        for split, split_groups in reserved.items():
            for group in split_groups:
                for row in by_species[species][group]:
                    row["split"] = split


def duplicate_report(rows: List[Dict[str, object]]) -> Dict[str, object]:
    exact: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        exact[str(row["sha256"])].append(str(row["relative_path"]))
    exact_dupes = {k: v for k, v in exact.items() if len(v) > 1}

    by_hash: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_hash[int(row["dhash"])].append(row)
    near_pairs = []
    hashes = sorted(by_hash)
    for i, h1 in enumerate(hashes):
        for h2 in hashes[i + 1:]:
            if bin(h1 ^ h2).count("1") <= 4:
                for a in by_hash[h1]:
                    for b in by_hash[h2]:
                        if a["split"] != b["split"]:
                            near_pairs.append(
                                {
                                    "a": a["relative_path"],
                                    "b": b["relative_path"],
                                    "a_split": a["split"],
                                    "b_split": b["split"],
                                }
                            )
    return {
        "exact_duplicate_groups": len(exact_dupes),
        "exact_duplicate_images": sum(len(v) - 1 for v in exact_dupes.values()),
        "near_duplicate_cross_split_pairs": len(near_pairs),
        "near_duplicate_examples": near_pairs[:5],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="extracted archive root holding the species folders")
    parser.add_argument("--out", default="data/output/egypli")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = discover(root)
    assign_splits(rows, args.seed)

    groups_by_split: Dict[str, set] = defaultdict(set)
    for row in rows:
        groups_by_split[str(row["split"])].add(str(row["group_id"]))
    for split, groups in groups_by_split.items():
        for other, other_groups in groups_by_split.items():
            if split < other and groups & other_groups:
                raise ValueError(f"capture group appears in both {split} and {other}")

    manifest = out / "manifest_species.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "class_name", "split", "group_id", "species", "sha256", "relative_path"])
        for row in sorted(rows, key=lambda r: str(r["relative_path"])):
            writer.writerow(
                [
                    str(row["path"]),
                    row["species"],
                    row["split"],
                    row["group_id"],
                    row["species"],
                    row["sha256"],
                    row["relative_path"],
                ]
            )

    counts = Counter((str(r["split"]), str(r["species"])) for r in rows)
    species = sorted({str(r["species"]) for r in rows})
    report = {
        "root": str(root),
        "images": len(rows),
        "species": species,
        "species_counts": dict(Counter(str(r["species"]) for r in rows)),
        "image_size": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
        "capture_days": sorted({str(r["group_id"]).split("-")[0].split(":")[1] for r in rows}),
        "groups_total": len({str(r["group_id"]) for r in rows}),
        "groups_per_split": {k: len(v) for k, v in sorted(groups_by_split.items())},
        "images_per_split": dict(Counter(str(r["split"]) for r in rows)),
        "split_by_species": {f"{s}|{c}": n for (s, c), n in sorted(counts.items())},
        "duplicates": duplicate_report(rows),
        "notes": [
            "species label comes from the release's species folder",
            "health labels are not shipped in the release, so no health task is prepared",
            "group_id is derived from the filename capture timestamp at one-minute resolution",
        ],
    }
    (out / "intake_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"images: {report['images']}  species: {len(species)}  groups: {report['groups_total']}")
    print(f"images per split: {report['images_per_split']}")
    print(f"groups per split: {report['groups_per_split']}")
    print(f"exact duplicate images: {report['duplicates']['exact_duplicate_images']}")
    print(f"near-duplicate cross-split pairs: {report['duplicates']['near_duplicate_cross_split_pairs']}")
    print(f"manifest: {manifest}")
    print(f"report: {out / 'intake_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
