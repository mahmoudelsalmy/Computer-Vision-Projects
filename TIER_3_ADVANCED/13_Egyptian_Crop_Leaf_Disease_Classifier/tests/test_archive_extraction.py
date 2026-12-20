"""Regression tests for safe extraction of the PlantVillage archive."""

import stat
import zipfile

import pytest

from src.fetch_data import extract_members


def _write_member(archive, name, payload=b"image-bytes", mode=0):
    info = zipfile.ZipInfo(name)
    if mode:
        info.external_attr = mode << 16
    archive.writestr(info, payload)


def test_extract_members_writes_valid_archive_member_under_destination(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, "plantvillage dataset/color/Tomato/leaf.jpg")

    destination = tmp_path / "output"
    with zipfile.ZipFile(archive_path) as archive:
        written = extract_members(
            archive,
            ["plantvillage dataset/color/Tomato/leaf.jpg"],
            str(destination),
        )

    assert written == 1
    assert (destination / "color" / "Tomato" / "leaf.jpg").read_bytes() == b"image-bytes"


@pytest.mark.parametrize(
    "member",
    [
        "plantvillage dataset/color/../escape.jpg",
        "plantvillage dataset/color/../../escape.jpg",
        "plantvillage dataset//etc/passwd",
        r"plantvillage dataset/color/..\\escape.jpg",
        "plantvillage dataset/C:/outside.jpg",
    ],
)
def test_extract_members_rejects_traversal_absolute_and_windows_paths(tmp_path, member):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member)

    destination = tmp_path / "output"
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="unsafe path"):
            extract_members(archive, [member], str(destination))

    assert not (tmp_path / "escape.jpg").exists()


def test_extract_members_rejects_symbolic_link_entries(tmp_path):
    archive_path = tmp_path / "symlink.zip"
    member = "plantvillage dataset/color/Tomato/link"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_member(archive, member, mode=stat.S_IFLNK | 0o777)

    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="symbolic links"):
            extract_members(archive, [member], str(tmp_path / "output"))
