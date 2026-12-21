"""Download the bounded CORD v2 subset this project is evaluated on.

CORD v2 is 1,000 real photographed receipts with per-line and per-word
quadrilateral annotations. The full dataset is about 2.1 GB of parquet; this
script downloads the validation split (100 receipts) and keeps a fixed subset of
them, writing both the images and a manifest that records the licence, the
attribution and exactly which receipts were used.

* Dataset: https://huggingface.co/datasets/naver-clova-ix/cord-v2
* Licence: CC BY 4.0 (see ``scripts/cord.py`` for the full attribution)

Usage::

    python scripts/fetch_cord.py --receipts 40
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import cord  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "data" / "input" / "cord"


def fetch(root: Path, receipts: int, force: bool) -> dict:
    paths = cord.subset_paths(root)
    parquet = cord.download(cord.raw_url(cord.SPLIT_FILE), paths["parquet"], force=force)
    subset = cord.load_receipts(parquet, receipts)
    if not subset:
        raise SystemExit("no receipts read from the parquet file")

    paths["images"].mkdir(parents=True, exist_ok=True)
    entries = []
    total_lines = 0
    total_words = 0
    for index, receipt in enumerate(subset):
        image = cv2.imdecode(np.frombuffer(receipt["image_bytes"], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"cannot decode receipt {index}")
        name = f"receipt_{index:03d}.png"
        cv2.imwrite(str(paths["images"] / name), image)
        lines = receipt["lines"]
        words = sum(len(line["words"]) for line in lines)
        total_lines += len(lines)
        total_words += words
        entries.append(
            {
                "index": index,
                "file": name,
                "source_path": receipt.get("image_path"),
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "lines": len(lines),
                "words": words,
            }
        )

    manifest = {
        "dataset": cord.REPO_ID,
        "dataset_url": cord.DATASET_URL,
        "licence": cord.LICENCE,
        "licence_url": cord.LICENCE_URL,
        "attribution": cord.ATTRIBUTION,
        "citation": cord.CITATION,
        "split": "validation",
        "retrieved": date.today().isoformat(),
        "receipts": len(entries),
        "lines": total_lines,
        "words": total_words,
        "note": (
            "CORD v2 is photographed receipts with per-line and per-word "
            "quadrilateral annotations. It is not a dataset of store price tags."
        ),
        "images": entries,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_summary(manifest: dict) -> Path:
    summary = {
        "dataset": manifest["dataset"],
        "dataset_url": manifest["dataset_url"],
        "licence": manifest["licence"],
        "licence_url": manifest["licence_url"],
        "attribution": manifest["attribution"],
        "retrieved": manifest["retrieved"],
        "split": manifest["split"],
        "receipts": manifest["receipts"],
        "lines": manifest["lines"],
        "words": manifest["words"],
        "image_sizes": sorted({(item["width"], item["height"]) for item in manifest["images"]})[:10],
        "note": manifest["note"],
    }
    out = PROJECT_ROOT / "docs" / "results" / "cord_dataset_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--receipts", type=int, default=40)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = fetch(Path(args.root), args.receipts, args.force)
    summary = write_summary(manifest)
    print(
        f"downloaded {manifest['receipts']} receipts, {manifest['lines']} annotated lines, "
        f"{manifest['words']} words"
    )
    print(f"licence: {manifest['licence']} ({manifest['licence_url']})")
    print(f"summary: {summary.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
