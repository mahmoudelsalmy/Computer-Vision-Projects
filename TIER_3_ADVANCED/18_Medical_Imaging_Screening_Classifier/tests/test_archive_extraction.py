"""Regression tests for safe extraction of the chest X-ray archive."""

import stat
import zipfile

import pytest

from fetch_data import ARCHIVE_ROOT, extract


def _write_member(archive, name, payload=b"image-data", mode=0):
    info = zipfile.ZipInfo(name)
    if mode:
        info.external_attr = mode << 16
    archive.writestr(info, payload)


def test_extract_writes_expected_dataset_file(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    member = f"{ARCHIVE_ROOT}/train/NORMAL/example.jpeg"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member)

    destination = tmp_path / "output"
    extract(str(archive_path), str(destination))

    assert (destination / "chest_xray" / "train" / "NORMAL" / "example.jpeg").read_bytes() == b"image-data"


@pytest.mark.parametrize(
    "suffix",
    [
        "../outside.jpeg",
        "../../outside.jpeg",
        r"..\\outside.jpeg",
        "C:/outside.jpeg",
    ],
)
def test_extract_rejects_unsafe_archive_paths(tmp_path, suffix):
    archive_path = tmp_path / "unsafe.zip"
    member = f"{ARCHIVE_ROOT}/{suffix}"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member)

    with pytest.raises(ValueError, match="unsafe path"):
        extract(str(archive_path), str(tmp_path / "output"))

    assert not (tmp_path / "outside.jpeg").exists()


def test_extract_rejects_symlink_entries(tmp_path):
    archive_path = tmp_path / "symlink.zip"
    member = f"{ARCHIVE_ROOT}/train/NORMAL/link.jpeg"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member, mode=stat.S_IFLNK | 0o777)

    with pytest.raises(ValueError, match="symbolic links"):
        extract(str(archive_path), str(tmp_path / "output"))
