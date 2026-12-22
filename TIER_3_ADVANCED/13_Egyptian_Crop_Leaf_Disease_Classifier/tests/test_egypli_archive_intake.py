"""Tests for the EgyPLI archive intake: labels from folders, groups from timestamps."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from src import intake_egypli_archive as intake
from src.train_egypli import _json_default


def _write_image(path, value=120, size=(32, 32)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(path)


def _make_archive(root, species=("Apple", "Fig"), sessions=3, per_session=2):
    """Two species, each with `sessions` capture minutes of `per_session` images."""
    for index, sp in enumerate(species):
        for minute in range(sessions):
            for shot in range(per_session):
                name = f"IMG_20240710_16{minute:02d}{shot:02d}.jpg"
                _write_image(root / sp / name, value=40 + index * 3 + minute * 10 + shot)


def test_parse_capture_reads_the_minute():
    assert intake.parse_capture("IMG_20240710_161156.jpg") == "20240710-1611"
    assert intake.parse_capture("IMG_20240710_161156_2.jpg") == "20240710-1611"


def test_parse_capture_rejects_a_name_without_a_timestamp():
    with pytest.raises(ValueError):
        intake.parse_capture("leaf.jpg")


def test_species_label_comes_from_the_folder_name(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root)
    rows = intake.discover(root)
    assert {row["species"] for row in rows} == {"Apple", "Fig"}
    assert len(rows) == 12


def test_group_never_crosses_splits(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root, sessions=4)
    rows = intake.discover(root)
    intake.assign_splits(rows, seed=7)

    seen = {}
    for row in rows:
        group, split = row["group_id"], row["split"]
        assert seen.setdefault(group, split) == split
    assert {row["split"] for row in rows} == {"train", "val", "test"}


def test_every_species_appears_in_every_split(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root, sessions=4)
    rows = intake.discover(root)
    intake.assign_splits(rows, seed=7)
    for split in ("train", "val", "test"):
        species = {row["species"] for row in rows if row["split"] == split}
        assert species == {"Apple", "Fig"}


def test_too_few_groups_is_an_error(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root, sessions=2)
    rows = intake.discover(root)
    with pytest.raises(ValueError, match="at least three"):
        intake.assign_splits(rows, seed=7)


def test_main_writes_manifest_and_report(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root, sessions=4)
    out = tmp_path / "out"
    assert intake.main(["--root", str(root), "--out", str(out), "--seed", "3"]) == 0

    with (out / "manifest_species.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and {"path", "class_name", "split", "group_id"} <= set(rows[0])
    assert {row["split"] for row in rows} == {"train", "val", "test"}

    report = json.loads((out / "intake_report.json").read_text())
    assert report["images"] == len(rows)
    assert report["duplicates"]["exact_duplicate_images"] == 0


def test_exact_duplicates_are_detected(tmp_path):
    root = tmp_path / "New_data"
    _make_archive(root, species=("Apple",), sessions=3, per_session=2)
    # Two identical pixels under different names: exact duplicates by hash.
    _write_image(root / "Apple" / "IMG_20240710_162000.jpg", value=40)
    _write_image(root / "Apple" / "IMG_20240710_162001.jpg", value=40)
    rows = intake.discover(root)
    report = intake.duplicate_report(rows)
    assert report["exact_duplicate_groups"] >= 1


def test_metrics_serialisation_handles_numpy():
    payload = {"accuracy": np.float64(0.9), "n": np.int64(3), "matrix": np.array([[1, 0], [0, 2]])}
    encoded = json.dumps(payload, default=_json_default)
    assert json.loads(encoded) == {"accuracy": 0.9, "n": 3, "matrix": [[1, 0], [0, 2]]}
