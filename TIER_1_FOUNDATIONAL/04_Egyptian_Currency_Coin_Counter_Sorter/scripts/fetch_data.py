"""Fetch the public Egyptian coin datasets used for evaluation.

The datasets are not committed to the repository. This script downloads them
from the Kaggle public API, which serves these two datasets without credentials,
and unpacks them under ``data/raw/``.

Both archives are third-party files, so unpacking is done member by member
instead of with ``ZipFile.extractall``: absolute member paths, members that
would land outside the target directory, and symlink members are rejected
before anything is written. An existing extraction is only replaced when
``--overwrite`` is passed, so a re-run cannot silently delete a directory tree.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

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


class UnsafeArchive(RuntimeError):
    """An archive member would escape the extraction directory or is not a file."""


def member_destination(member: zipfile.ZipInfo, root: Path) -> Path:
    """Return where ``member`` is written under ``root``, or raise.

    ``root`` must be resolved. Absolute paths (POSIX or drive-letter), any
    ``..`` component, symlinks and special files are refused.
    """
    name = member.filename
    pure = PurePosixPath(name.replace("\\", "/"))
    if pure.is_absolute() or (pure.parts and pure.parts[0].endswith(":")):
        raise UnsafeArchive(f"absolute member path: {name!r}")
    if ".." in pure.parts:
        raise UnsafeArchive(f"member path escapes the target: {name!r}")
    kind = stat.S_IFMT(member.external_attr >> 16)
    if kind == stat.S_IFLNK:
        raise UnsafeArchive(f"symlink member refused: {name!r}")
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise UnsafeArchive(f"special-file member refused: {name!r}")
    destination = root.joinpath(*pure.parts)
    if not destination.resolve().is_relative_to(root):
        raise UnsafeArchive(f"member path escapes the target: {name!r}")
    return destination


def safe_extract(archive: Path, target: Path) -> int:
    """Unpack ``archive`` into ``target`` after checking every member.

    Returns the number of files written. The whole member list is validated
    before the first byte is written, so a bad archive leaves no partial tree.
    """
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    written = 0
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        for member in members:
            member_destination(member, root)
        for member in members:
            destination = member_destination(member, root)
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, open(destination, "wb") as sink:
                shutil.copyfileobj(source, sink)
            written += 1
    return written


def download(slug: str, destination: Path) -> Path:
    url = f"{BASE_URL}/{slug}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=180) as response, open(destination, "wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"  saved {destination} ({destination.stat().st_size} bytes)")
    return destination


def unpack(archive: Path, target: Path, overwrite: bool = False) -> int:
    if target.exists():
        if any(target.iterdir()):
            if not overwrite:
                raise UnsafeArchive(
                    f"{target} already holds an extraction; pass --overwrite to replace it"
                )
            shutil.rmtree(target)
    safe_extract(archive, target)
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing extraction under data/raw/ (default: refuse)",
    )
    args = parser.parse_args(argv)

    names = args.name or sorted(DATASETS)
    summary = {}
    for name in names:
        entry = DATASETS[name]
        archive = RAW_DIR / f"{name}.zip"
        download(entry["slug"], archive)
        try:
            count = unpack(archive, RAW_DIR / name, overwrite=args.overwrite)
        except UnsafeArchive as error:
            print(f"refusing to unpack {archive}: {error}", file=sys.stderr)
            return 1
        if not args.keep_archive:
            archive.unlink()
        summary[name] = {"slug": entry["slug"], "images": count, "path": str(RAW_DIR / name)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
