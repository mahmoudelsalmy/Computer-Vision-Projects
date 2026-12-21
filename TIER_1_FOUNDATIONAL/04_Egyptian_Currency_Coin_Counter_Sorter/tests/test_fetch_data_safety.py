"""Archive handling in ``scripts/fetch_data.py``.

The downloader unpacks third-party archives, so these tests cover the member
checks (absolute paths, traversal, symlinks), the overwrite policy, and that a
rejected archive leaves no partial tree behind. No network access is needed.
"""

from __future__ import annotations

import importlib.util
import stat
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FETCH_DATA = PROJECT_ROOT / "scripts" / "fetch_data.py"


def load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_data", FETCH_DATA)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("fetch_data", module)
    spec.loader.exec_module(module)
    return module


fetch_data = load_fetch_module()


def write_zip(path: Path, entries) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, payload in entries:
            bundle.writestr(name, payload)
    return path


def symlink_member(name: str) -> zipfile.ZipInfo:
    member = zipfile.ZipInfo(name)
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    return member


def test_extracts_regular_members(tmp_path):
    archive = write_zip(
        tmp_path / "good.zip",
        [("a.txt", "one"), ("nested/b.txt", "two")],
    )
    target = tmp_path / "out"

    written = fetch_data.safe_extract(archive, target)

    assert written == 2
    assert (target / "a.txt").read_text() == "one"
    assert (target / "nested" / "b.txt").read_text() == "two"


def test_rejects_absolute_member(tmp_path):
    archive = write_zip(tmp_path / "abs.zip", [("/etc/passwd", "nope")])

    with pytest.raises(fetch_data.UnsafeArchive, match="absolute"):
        fetch_data.safe_extract(archive, tmp_path / "out")


def test_rejects_parent_traversal(tmp_path):
    archive = write_zip(tmp_path / "escape.zip", [("../../escaped.txt", "nope")])
    target = tmp_path / "out"

    with pytest.raises(fetch_data.UnsafeArchive, match="escapes"):
        fetch_data.safe_extract(archive, target)

    assert not (tmp_path / "escaped.txt").exists()
    assert not (target.parent.parent / "escaped.txt").exists()


def test_rejects_symlink_member(tmp_path):
    archive = write_zip(
        tmp_path / "link.zip",
        [("a.txt", "one"), (symlink_member("link"), "/etc/passwd")],
    )

    with pytest.raises(fetch_data.UnsafeArchive, match="symlink"):
        fetch_data.safe_extract(archive, tmp_path / "out")


def test_rejected_archive_writes_nothing(tmp_path):
    archive = write_zip(
        tmp_path / "mixed.zip",
        [("first.txt", "one"), ("../escape.txt", "two")],
    )
    target = tmp_path / "out"

    with pytest.raises(fetch_data.UnsafeArchive):
        fetch_data.safe_extract(archive, target)

    assert not (target / "first.txt").exists()


def test_refuses_existing_tree_without_overwrite(tmp_path):
    archive = write_zip(tmp_path / "data.zip", [("a.txt", "new")])
    target = tmp_path / "raw"
    target.mkdir()
    (target / "keep.txt").write_text("old")

    with pytest.raises(fetch_data.UnsafeArchive, match="overwrite"):
        fetch_data.unpack(archive, target)

    assert (target / "keep.txt").read_text() == "old"
    assert not (target / "a.txt").exists()


def test_overwrite_replaces_existing_tree(tmp_path):
    archive = write_zip(tmp_path / "data.zip", [("a.txt", "new")])
    target = tmp_path / "raw"
    target.mkdir()
    (target / "keep.txt").write_text("old")

    images = fetch_data.unpack(archive, target, overwrite=True)

    assert images == 0
    assert (target / "a.txt").read_text() == "new"
    assert not (target / "keep.txt").exists()


def test_counts_image_files(tmp_path):
    archive = write_zip(
        tmp_path / "images.zip",
        [("photos/one.jpg", "x"), ("photos/two.PNG", "y"), ("notes.txt", "z")],
    )

    images = fetch_data.unpack(archive, tmp_path / "raw")

    assert images == 2
