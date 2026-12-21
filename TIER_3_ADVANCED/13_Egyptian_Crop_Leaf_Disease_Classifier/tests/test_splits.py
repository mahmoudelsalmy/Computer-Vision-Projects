"""Splitting is stratified, deterministic and disjoint."""

from __future__ import annotations

import os

import pytest

from src import splits


def _counts(records, split):
    counts = {}
    for row in records:
        if row["split"] == split:
            counts[row["class_name"]] = counts.get(row["class_name"], 0) + 1
    return counts


def test_scan_reports_classes_and_skips_empty_directories(synthetic_root):
    (synthetic_root / "Empty___class").mkdir()
    (synthetic_root / "notes.txt").write_text("not a class directory")

    classes, skipped = splits.scan_class_dirs(str(synthetic_root))

    assert sorted(classes) == sorted(
        ["Crop___healthy", "Crop___diseased", "Other_crop___healthy"]
    )
    assert skipped == ["Empty___class"]
    assert len(classes["Crop___healthy"]) == 12
    assert all(path.startswith("Crop___healthy/") for path in classes["Crop___healthy"])


def test_scan_raises_on_a_tree_without_images(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    with pytest.raises(splits.EmptyDatasetError):
        splits.scan_class_dirs(str(empty))


def test_scan_raises_on_a_missing_directory(tmp_path):
    with pytest.raises(splits.EmptyDatasetError):
        splits.scan_class_dirs(str(tmp_path / "absent"))


def test_split_is_deterministic(synthetic_root):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    first = splits.build_split(classes, seed=7)
    second = splits.build_split(classes, seed=7)
    assert first == second


def test_a_different_seed_moves_images_between_splits(synthetic_root):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    first = {row["path"]: row["split"] for row in splits.build_split(classes, seed=1)}
    second = {row["path"]: row["split"] for row in splits.build_split(classes, seed=2)}
    assert first != second
    assert set(first) == set(second)


def test_splits_are_disjoint_and_cover_every_class(synthetic_root):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    records = splits.build_split(classes, seed=3)

    splits.verify_split(records)  # raises when a path is reused or a class is missing

    seen = {}
    for row in records:
        assert row["path"] not in seen
        seen[row["path"]] = row["split"]
    for split in splits.SPLIT_NAMES:
        assert set(_counts(records, split)) == set(classes)


def test_caps_bound_each_split(synthetic_root):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    caps = splits.SplitCaps(test_cap=2, val_cap=2, train_cap=4)
    records = splits.build_split(classes, seed=5, caps=caps)
    for split, cap in (("train", 4), ("val", 2), ("test", 2)):
        counts = _counts(records, split)
        assert set(counts) == set(classes)
        assert max(counts.values()) <= cap


def test_no_image_is_used_twice_across_splits(synthetic_root):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    records = splits.build_split(classes, seed=11)
    train_paths = {row["path"] for row in records if row["split"] == "train"}
    test_paths = {row["path"] for row in records if row["split"] == "test"}
    val_paths = {row["path"] for row in records if row["split"] == "val"}
    assert not (train_paths & test_paths)
    assert not (train_paths & val_paths)
    assert not (val_paths & test_paths)


def test_small_classes_still_get_a_sample_in_every_split():
    assert splits.split_counts(3, splits.SplitCaps()) == (1, 1, 1)
    assert splits.split_counts(4, splits.SplitCaps()) == (2, 1, 1)
    with pytest.raises(ValueError):
        splits.split_counts(2, splits.SplitCaps())


def test_manifest_round_trip(synthetic_root, tmp_path):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    records = splits.build_split(classes, seed=13)
    path = tmp_path / "manifest.csv"
    splits.write_manifest(records, str(path))

    reloaded = splits.read_manifest(str(path))
    assert reloaded == records
    summary = splits.split_summary(reloaded)
    assert sum(sum(summary[s].values()) for s in splits.SPLIT_NAMES) == len(records)


def test_read_manifest_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        splits.read_manifest(str(tmp_path / "absent.csv"))
