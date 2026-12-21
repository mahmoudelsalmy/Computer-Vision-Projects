"""Regression tests for safe AHCD ZIP extraction."""

import stat
import zipfile

import pytest

from scripts.fetch_ahcd import TRAIN_DIR, extract


def _write_member(archive, name, payload=b"png-data", mode=0):
    info = zipfile.ZipInfo(name)
    if mode:
        info.external_attr = mode << 16
    archive.writestr(info, payload)


def test_extract_writes_expected_training_member(tmp_path):
    archive_path = tmp_path / "ahcd.zip"
    member = f"{TRAIN_DIR}/id_1_label_1.png"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member)

    destination = tmp_path / "dataset"
    extract(archive_path, destination)

    assert (destination / member).read_bytes() == b"png-data"


@pytest.mark.parametrize(
    "suffix",
    [
        "../escape.png",
        "../../escape.png",
        r"..\\escape.png",
        "C:/outside.png",
    ],
)
def test_extract_rejects_unsafe_member_paths(tmp_path, suffix):
    archive_path = tmp_path / "unsafe.zip"
    member = f"{TRAIN_DIR}/{suffix}"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member)

    with pytest.raises(ValueError, match="unsafe path"):
        extract(archive_path, tmp_path / "dataset")

    assert not (tmp_path / "escape.png").exists()


def test_extract_rejects_symlink_member(tmp_path):
    archive_path = tmp_path / "symlink.zip"
    member = f"{TRAIN_DIR}/link.png"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member, mode=stat.S_IFLNK | 0o777)

    with pytest.raises(ValueError, match="symbolic links"):
        extract(archive_path, tmp_path / "dataset")
