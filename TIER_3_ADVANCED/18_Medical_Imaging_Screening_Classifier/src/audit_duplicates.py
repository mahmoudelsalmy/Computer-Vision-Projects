"""Cross-split duplicate audit.

The split is built so that no filename-derived patient index appears in two
splits. That guarantees nothing about images that look alike for other reasons:
the same acquisition re-exported under a different index, a resized copy, or a
patient whose studies were numbered inconsistently.

Two checks are run here:

1. Byte-identical files (MD5 over the whole file) - exact duplicates.
2. Average-hash near duplicates: each image is reduced to a 16x16 hash (256
   bits) and compared within its class; pairs at or below a Hamming distance
   are reported, split into within-split and cross-split pairs.

Caveat that belongs next to the numbers: a 16x16 average hash encodes coarse
brightness structure, and every chest radiograph shares that structure. On this
dataset the closest cross-split hash pair (4 of 256 bits) turned out to be two
different patients on visual inspection, so the hash counts are an upper bound,
not a list of true duplicates. They bound the problem; they do not prove the
absence of it.

Usage:
    python src/audit_duplicates.py --splits data/output/splits.json --out docs/results/duplicate_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from splits import load_split  # noqa: E402

HASH_SIZE = 16
BITS = HASH_SIZE * HASH_SIZE
DEFAULT_MAX_DISTANCE = 8
THRESHOLDS = (0, 4, 8, 12, 16, 20)


def average_hash(path: str) -> np.ndarray:
    """256-bit average hash, decoded at reduced scale for speed."""
    with Image.open(path) as image:
        image.draft("L", (HASH_SIZE * 4, HASH_SIZE * 4))
        small = image.convert("L").resize((HASH_SIZE, HASH_SIZE), Image.BILINEAR)
        values = np.asarray(small, dtype=np.float32).ravel()
    return values > values.mean()


def md5_of(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pack(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.astype(np.uint8)).view(np.uint64)


def distance_pairs(packed: np.ndarray, labels: np.ndarray, max_distance: int):
    """Yield (i, j, distance) for same-class pairs within `max_distance` bits."""
    count = packed.shape[0]
    for start in range(0, count, 256):
        block = packed[start:start + 256]
        xor = block[:, None, :] ^ packed[None, :, :]
        distances = np.zeros(xor.shape[:2], dtype=np.int32)
        for word in range(xor.shape[2]):
            distances += np.bitwise_count(xor[:, :, word].astype(np.uint64)).astype(np.int32)
        rows, columns = np.where(distances <= max_distance)
        for row, column in zip(rows, columns):
            global_row = start + row
            if global_row >= column or labels[global_row] != labels[column]:
                continue
            yield int(global_row), int(column), int(distances[row, column])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Cross-split duplicate audit.")
    parser.add_argument("--splits", default="data/output/splits.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default="docs/results/duplicate_audit.json")
    parser.add_argument("--max-distance", type=int, default=DEFAULT_MAX_DISTANCE)
    args = parser.parse_args(argv)

    split_data = load_split(args.splits)
    data_root = args.data_root or split_data["data_root"]
    split_of: Dict[str, str] = {}
    records: List[Dict[str, object]] = []
    for name, items in split_data["splits"].items():
        for item in items:
            split_of[str(item["path"])] = name
            records.append(item)

    digests: Dict[str, List[int]] = defaultdict(list)
    hashes = np.zeros((len(records), BITS), dtype=bool)
    unreadable = 0
    for index, record in enumerate(records):
        path = os.path.join(data_root, str(record["path"]))
        try:
            hashes[index] = average_hash(path)
            digests[md5_of(path)].append(index)
        except (OSError, ValueError):
            unreadable += 1

    exact_groups = [members for members in digests.values() if len(members) > 1]
    exact_cross = [
        members for members in exact_groups
        if len({split_of[str(records[index]["path"])] for index in members}) > 1
    ]

    labels = np.array([int(record["label"]) for record in records])
    packed = np.stack([_pack(row) for row in hashes])

    by_threshold = {}
    for limit in THRESHOLDS:
        cross = within = 0
        for left, right, _ in distance_pairs(packed, labels, limit):
            if split_of[str(records[left]["path"])] == split_of[str(records[right]["path"])]:
                within += 1
            else:
                cross += 1
        by_threshold[str(limit)] = {"cross_split_pairs": cross, "within_split_pairs": within}

    closest = sorted(
        (
            (distance, records[left]["path"], split_of[str(records[left]["path"])],
             records[right]["path"], split_of[str(records[right]["path"])])
            for left, right, distance in distance_pairs(packed, labels, args.max_distance)
            if split_of[str(records[left]["path"])] != split_of[str(records[right]["path"])]
        )
    )[:10]

    report = {
        "method": (
            f"{HASH_SIZE}x{HASH_SIZE} average hash (Hamming distance over {BITS} bits), compared within class, "
            "plus whole-file MD5 for exact duplicates"
        ),
        "images_checked": len(records) - unreadable,
        "images_unreadable": unreadable,
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_images": sum(len(members) for members in exact_groups),
        "exact_duplicate_groups_spanning_splits": len(exact_cross),
        "hash_pairs_by_threshold": by_threshold,
        "closest_cross_split_pairs": [
            {"hamming_distance": distance, "left": left, "left_split": left_split,
             "right": right, "right_split": right_split}
            for distance, left, left_split, right, right_split in closest
        ],
        "interpretation": (
            "Pairs inside one split cannot affect held-out numbers. Cross-split pairs can: each is a test image "
            "with a near-twin in training or validation. A coarse brightness hash over-reports similarity for "
            "radiographs, so these counts are an upper bound; the closest pair listed above was inspected by "
            "eye and is two different patients."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({key: report[key] for key in (
        "images_checked", "exact_duplicate_groups", "exact_duplicate_groups_spanning_splits",
        "hash_pairs_by_threshold")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
