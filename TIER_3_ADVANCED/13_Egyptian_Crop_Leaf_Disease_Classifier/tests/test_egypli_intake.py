from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from src.prepare_egypli import make_grouped_splits, read_annotations


def _fixture_dataset(tmp_path: Path):
    root = tmp_path / "images"
    root.mkdir()
    csv_path = tmp_path / "labels.csv"
    species_names = ["apple", "berry", "fig", "guava", "orange", "plum", "persimmon", "tomato"]
    rows = []
    for class_index, species in enumerate(species_names):
        folder = root / species.title()
        folder.mkdir()
        for sample in range(10):
            name = f"img_{sample}.jpg"
            image = Image.new("RGB", (16, 16), (class_index * 20, sample * 10, class_index + sample))
            image.save(folder / name)
            rows.append({
                "relative_path": f"{species.title()}/{name}",
                "species": species,
                "health": "healthy" if sample % 2 == 0 else "diseased",
                "group_id": f"{species}_{sample}",
            })
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "species", "health", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    return root, csv_path


def test_read_annotations_and_make_both_task_splits(tmp_path):
    root, csv_path = _fixture_dataset(tmp_path)
    rows = read_annotations(csv_path, root)
    assert len(rows) == 80
    for task in ("species", "health"):
        manifest = make_grouped_splits(rows, task, seed=42)
        assert {row["class_name"] for row in manifest} == (
            {row["species"] for row in rows} if task == "species" else {"healthy", "diseased"}
        )
        assert len({row["path"] for row in manifest}) == len(manifest)
        group_splits = {}
        for row in manifest:
            group_splits.setdefault(row["group_id"], set()).add(row["split"])
        assert all(len(splits) == 1 for splits in group_splits.values())
        assert {row["split"] for row in manifest} == {"train", "val", "test"}


def test_rejects_unknown_health_label(tmp_path):
    root, csv_path = _fixture_dataset(tmp_path)
    text = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(text.replace("healthy", "maybe", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="health must be"):
        read_annotations(csv_path, root)


def test_rejects_path_traversal(tmp_path):
    root, csv_path = _fixture_dataset(tmp_path)
    text = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(text.replace("Apple/img_0.jpg", "../outside.jpg", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe"):
        read_annotations(csv_path, root)


def test_requires_authoritative_group_id(tmp_path):
    root, csv_path = _fixture_dataset(tmp_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    for row in rows:
        row.pop("group_id")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "species", "health"])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="group_id"):
        read_annotations(csv_path, root)


def test_rejects_blank_group_id(tmp_path):
    root, csv_path = _fixture_dataset(tmp_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    rows[0]["group_id"] = " "
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "species", "health", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="group_id"):
        read_annotations(csv_path, root)
