"""Dataset tests: transform shape, and behaviour on an unreadable image."""

import os

import pytest
import torch
from PIL import Image

from data import ChestXrayDataset, class_counts, inverse_frequency_weights


def make_dataset(tmp_path, sizes=(64, 48, 80), corrupt=True):
    records = []
    for index, size in enumerate(sizes):
        directory = tmp_path / ("NORMAL" if index % 2 else "PNEUMONIA")
        directory.mkdir(exist_ok=True)
        path = directory / f"person{index}_bacteria_{index}.jpeg"
        Image.new("L", (size, size + 20), color=index * 40).save(path)
        records.append(
            {
                "path": os.path.relpath(path, tmp_path),
                "label": index % 2,
                "class": "PNEUMONIA" if index % 2 == 0 else "NORMAL",
                "group": f"p{index}",
                "group_inferred": True,
                "source_split": "train",
            }
        )
    if corrupt:
        bad = tmp_path / "PNEUMONIA" / "person99_bacteria_99.jpeg"
        bad.write_bytes(b"not an image")
        records.append(
            {
                "path": os.path.relpath(bad, tmp_path),
                "label": 0,
                "class": "PNEUMONIA",
                "group": "p99",
                "group_inferred": True,
                "source_split": "train",
            }
        )
    return ChestXrayDataset(str(tmp_path), records, image_size=32, train=False), records


def test_item_shapes_and_types(tmp_path):
    dataset, records = make_dataset(tmp_path, corrupt=False)
    item = dataset[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["image"].dtype == torch.float32
    assert item["label"].dtype == torch.long
    assert bool(item["valid"]) is True
    assert len(dataset) == len(records)


def test_unreadable_image_returns_a_marked_zero_tensor(tmp_path):
    dataset, records = make_dataset(tmp_path)
    bad_index = len(records) - 1
    item = dataset[bad_index]
    assert bool(item["valid"]) is False
    assert item["image"].shape == (3, 32, 32)
    assert torch.count_nonzero(item["image"]) == 0


def test_readable_images_are_unaffected_by_a_corrupt_neighbour(tmp_path):
    dataset, records = make_dataset(tmp_path)
    valid_flags = [bool(dataset[index]["valid"]) for index in range(len(dataset))]
    assert valid_flags[: len(records) - 1] == [True] * (len(records) - 1)
    assert valid_flags[-1] is False


def test_path_of_resolves_against_the_data_root(tmp_path):
    dataset, _ = make_dataset(tmp_path, corrupt=False)
    assert os.path.exists(dataset.path_of(0))


def test_class_counts_and_inverse_frequency_weights():
    records = [{"label": 0}] * 30 + [{"label": 1}] * 70
    counts = class_counts(records)
    assert counts == [30, 70]
    weights = inverse_frequency_weights(counts)
    # The minority class must receive the larger weight, and the mean must be 1.
    assert weights[0] > weights[1]
    assert float(weights.mean()) == pytest.approx(1.0)


def test_inverse_frequency_weights_ignore_empty_classes():
    weights = inverse_frequency_weights([10, 0])
    assert weights[1] == 0.0
