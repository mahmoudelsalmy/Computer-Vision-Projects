"""Download and unpack the ShanghaiTech crowd-counting dataset.

The images and annotations are not part of this repository. This script fetches
a public Kaggle mirror of ShanghaiTech over the plain HTTP API, which needs no
account and no API token, checks the archive against a recorded SHA-256, and
unpacks it under ``data/input``.

Licence position, checked before use and repeated in the README:

* ShanghaiTech was released by Zhang et al. (CVPR 2016) for academic research.
  It is not a public-domain or permissively licensed dataset; the authors
  distribute it for non-commercial research and ask that it not be
  redistributed.
* The Kaggle listing used here is an unofficial mirror and declares its licence
  as "Unknown". That is a weaker statement than the original terms, so treat
  the original research-only terms as the binding ones.
* Nothing from the dataset is committed to this repository. It is used locally
  for training and evaluation only, and the results in the README are reported
  as research-protocol numbers on that dataset, not as a cleared product.

Usage::

    python scripts/fetch_dataset.py                # -> data/input/ShanghaiTech
    python scripts/fetch_dataset.py --dest data/input --force
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/tthien/shanghaitech"
ARCHIVE_NAME = "shanghaitech.zip"
EXPECTED_BYTES = 348994252
EXPECTED_SHA256 = "af5dc0978d676abc9f559540c24a903d18ab449206b970f0cc90f90e733146e3"
EXPECTED_COUNTS = {
    "part_A/train_data": 300,
    "part_A/test_data": 182,
    "part_B/train_data": 400,
    "part_B/test_data": 316,
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(destination: Path) -> Path:
    print(f"downloading {DATASET_URL}")
    with urllib.request.urlopen(DATASET_URL, timeout=120) as response, destination.open(
        "wb"
    ) as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    return destination


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/input", help="where to unpack the dataset")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--skip-verify", action="store_true",
                        help="skip the size and checksum check (not recommended)")
    args = parser.parse_args(argv)

    destination = Path(args.dest)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / ARCHIVE_NAME
    extracted = destination / "ShanghaiTech"

    if extracted.is_dir() and not args.force:
        print(f"{extracted} already exists; pass --force to re-download")
    else:
        if not archive.is_file() or args.force:
            download(archive)
        size = archive.stat().st_size
        print(f"archive: {archive} ({size} bytes)")
        if not args.skip_verify:
            if size != EXPECTED_BYTES:
                print(f"unexpected size: expected {EXPECTED_BYTES}, got {size}",
                      file=sys.stderr)
                return 1
            digest = sha256_of(archive)
            if digest != EXPECTED_SHA256:
                print(f"checksum mismatch: {digest}", file=sys.stderr)
                return 1
            print("size and SHA-256 match the recorded values")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(destination)

    if not extracted.is_dir():
        print(f"expected {extracted} after extraction", file=sys.stderr)
        return 1

    print("split sizes found:")
    for split, expected in EXPECTED_COUNTS.items():
        images = extracted / split / "images"
        found = len(list(images.glob("*.jpg"))) if images.is_dir() else 0
        status = "ok" if found == expected else f"expected {expected}"
        print(f"  {split}: {found} images ({status})")

    print(
        "\nlicence: ShanghaiTech is released for academic research use; this "
        "mirror declares its licence as unknown. Do not redistribute the images "
        "or annotations, and do not commit them to this repository."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
