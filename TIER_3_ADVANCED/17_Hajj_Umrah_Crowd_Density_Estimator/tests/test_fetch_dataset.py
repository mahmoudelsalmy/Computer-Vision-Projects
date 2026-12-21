"""Archive handling in ``scripts/fetch_dataset.py``.

The ShanghaiTech download is unpacked from a third-party zip, so these tests
cover the member checks (absolute paths, traversal, symlinks), the
no-partial-write guarantee, and the rule that an unverified archive is not
unpacked on ``--skip-verify`` alone. No network access is needed.
"""

from __future__ import annotations

import importlib.util
import stat
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FETCH = PROJECT_ROOT / "scripts" / "fetch_dataset.py"


def load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_dataset", FETCH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("fetch_dataset", module)
    spec.loader.exec_module(module)
    return module


fetch_dataset = load_fetch_module()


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
        [("ShanghaiTech/part_A/train_data/images/1.jpg", "one"), ("readme.txt", "two")],
    )
    target = tmp_path / "input"

    written = fetch_dataset.safe_extract(archive, target)

    assert written == 2
    assert (target / "ShanghaiTech/part_A/train_data/images/1.jpg").read_text() == "one"


def test_rejects_absolute_member(tmp_path):
    archive = write_zip(tmp_path / "abs.zip", [("/tmp/shanghaitech.txt", "nope")])

    with pytest.raises(fetch_dataset.UnsafeArchive, match="absolute"):
        fetch_dataset.safe_extract(archive, tmp_path / "input")


def test_rejects_parent_traversal(tmp_path):
    archive = write_zip(tmp_path / "escape.zip", [("ShanghaiTech/../../../escaped.txt", "nope")])
    target = tmp_path / "input"

    with pytest.raises(fetch_dataset.UnsafeArchive, match="escapes"):
        fetch_dataset.safe_extract(archive, target)

    assert not (tmp_path / "escaped.txt").exists()


def test_rejects_symlink_member(tmp_path):
    archive = write_zip(
        tmp_path / "link.zip",
        [("ok.txt", "one"), (symlink_member("ShanghaiTech/link"), "/etc/passwd")],
    )

    with pytest.raises(fetch_dataset.UnsafeArchive, match="symlink"):
        fetch_dataset.safe_extract(archive, tmp_path / "input")


def test_rejected_archive_writes_nothing(tmp_path):
    archive = write_zip(tmp_path / "mixed.zip", [("first.txt", "one"), ("../escape.txt", "two")])
    target = tmp_path / "input"

    with pytest.raises(fetch_dataset.UnsafeArchive):
        fetch_dataset.safe_extract(archive, target)

    assert not (target / "first.txt").exists()


def test_skip_verify_alone_refuses_to_unpack(tmp_path, capsys):
    exit_code = fetch_dataset.main(["--dest", str(tmp_path), "--skip-verify"])

    assert exit_code == 1
    assert "--allow-unverified" in capsys.readouterr().err
    assert not (tmp_path / fetch_dataset.ARCHIVE_NAME).exists()
