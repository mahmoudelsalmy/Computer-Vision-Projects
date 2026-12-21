"""Download and unpack the ShanghaiTech crowd-counting dataset.

The images and annotations are not part of this repository. This script fetches
a public Kaggle mirror of ShanghaiTech over the plain HTTP API, which needs no
account and no API token, checks the archive against a recorded SHA-256, and
unpacks it under ``data/input``.

The archive is third-party data, so it is unpacked member by member instead of
with ``ZipFile.extractall``: absolute member paths, members that would land
outside the destination, symlink members and special files are rejected before
anything is written. The size and checksum check is not optional in practice:
``--skip-verify`` on its own refuses to unpack, and extracting an unverified
archive needs the second, explicit ``--allow-unverified`` flag.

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
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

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


class UnsafeArchive(RuntimeError):
    """An archive member would escape the destination or is not a regular file."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise UnsafeArchive(f"member path escapes the destination: {name!r}")
    kind = stat.S_IFMT(member.external_attr >> 16)
    if kind == stat.S_IFLNK:
        raise UnsafeArchive(f"symlink member refused: {name!r}")
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise UnsafeArchive(f"special-file member refused: {name!r}")
    destination = root.joinpath(*pure.parts)
    if not destination.resolve().is_relative_to(root):
        raise UnsafeArchive(f"member path escapes the destination: {name!r}")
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
                        help="skip the size and checksum check (refuses to unpack on its own)")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="unpack an archive whose size and checksum were not checked")
    args = parser.parse_args(argv)

    if args.skip_verify and not args.allow_unverified:
        print(
            "--skip-verify no longer unpacks an unchecked archive on its own: a "
            "corrupt or substituted download would be extracted as-is. Pass "
            "--allow-unverified as well if you accept that risk.",
            file=sys.stderr,
        )
        return 1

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
        else:
            print("WARNING: extracting an archive whose size and SHA-256 were not checked",
                  file=sys.stderr)
        try:
            written = safe_extract(archive, destination)
        except UnsafeArchive as error:
            print(f"refusing to unpack {archive}: {error}", file=sys.stderr)
            return 1
        print(f"unpacked {written} files into {destination}")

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
