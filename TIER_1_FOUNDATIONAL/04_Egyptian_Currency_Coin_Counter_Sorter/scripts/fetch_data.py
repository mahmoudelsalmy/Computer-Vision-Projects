"""Fetch the public Egyptian coin datasets used for evaluation.

The datasets are not committed to the repository. This script downloads them
from the Kaggle public API, which serves these two datasets without credentials,
and unpacks them under ``data/raw/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = {
    "osama": {
        "slug": "osamaomargaweesh/egyptian-coins",
        "note": "Roboflow COCO export, 99 images in 3 classes, scattered coins",
    },
    "amrable": {
        "slug": "amrable/egyptian-coins",
        "note": "14 unlabelled JPEG photos",
    },
}

BASE_URL = "https://www.kaggle.com/api/v1/datasets/download"


def download(slug: str, destination: Path) -> Path:
    url = f"{BASE_URL}/{slug}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=180) as response, open(destination, "wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"  saved {destination} ({destination.stat().st_size} bytes)")
    return destination


def unpack(archive: Path, target: Path) -> int:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    files = [p for p in target.rglob("*") if p.is_file()]
    images = [p for p in files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    print(f"  unpacked {len(files)} files ({len(images)} images) into {target}")
    return len(images)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        choices=sorted(DATASETS),
        action="append",
        help="dataset to fetch (default: all)",
    )
    parser.add_argument("--keep-archive", action="store_true", help="keep the downloaded zip")
    args = parser.parse_args(argv)

    names = args.name or sorted(DATASETS)
    summary = {}
    for name in names:
        entry = DATASETS[name]
        archive = RAW_DIR / f"{name}.zip"
        download(entry["slug"], archive)
        count = unpack(archive, RAW_DIR / name)
        if not args.keep_archive:
            archive.unlink()
        summary[name] = {"slug": entry["slug"], "images": count, "path": str(RAW_DIR / name)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
