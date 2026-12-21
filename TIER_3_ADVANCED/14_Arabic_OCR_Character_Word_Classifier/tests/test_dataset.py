import numpy as np
import pytest

from src.dataset import (
    CLASS_TABLE,
    NUM_CLASSES,
    AhcdDataset,
    class_mapping,
    discover,
    index_to_label,
    label_to_index,
    parse_label_from_filename,
    stratified_split,
)


def test_parse_label_from_valid_filenames():
    assert parse_label_from_filename("id_1_label_1.png") == 1
    assert parse_label_from_filename("id_13440_label_28.png") == 28
    assert parse_label_from_filename("/some/dir/id_6051_label_1.PNG") == 1


@pytest.mark.parametrize(
    "name",
    ["image.png", "id_1_label.png", "id_label_3.png", "id_1_label_0.png", "id_1_label_29.png"],
)
def test_parse_label_rejects_malformed_or_out_of_range_names(name):
    with pytest.raises(ValueError):
        parse_label_from_filename(name)


def test_class_mapping_is_complete_and_consistent():
    mapping = class_mapping()
    assert len(mapping) == NUM_CLASSES == 28
    assert [entry["index"] for entry in mapping] == list(range(28))
    assert [entry["label"] for entry in mapping] == list(range(1, 29))
    assert len({entry["char"] for entry in mapping}) == 28
    assert len({entry["name"] for entry in mapping}) == 28
    for entry in mapping:
        assert CLASS_TABLE[entry["label"]] == (entry["char"], entry["name"])


def test_label_index_round_trip():
    for label in range(1, 29):
        assert index_to_label(label_to_index(label)) == label
    with pytest.raises(ValueError):
        label_to_index(0)
    with pytest.raises(ValueError):
        index_to_label(28)


def test_stratified_split_is_reproducible_and_disjoint():
    labels = [label for label in range(1, 29) for _ in range(10)]
    train_a, val_a = stratified_split(labels, val_fraction=0.2, seed=7)
    train_b, val_b = stratified_split(labels, val_fraction=0.2, seed=7)
    assert train_a == train_b and val_a == val_b
    assert not set(train_a) & set(val_a)
    assert len(train_a) + len(val_a) == len(labels)

    labels_arr = np.asarray(labels)
    assert set(labels_arr[val_a].tolist()) == set(range(1, 29))
    # every class contributes the same number of validation samples
    counts = np.bincount(labels_arr[val_a])
    assert len(set(counts[1:].tolist())) == 1


def test_stratified_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        stratified_split([1, 2, 3], val_fraction=1.0)


def test_discover_and_dataset_shapes(tiny_ahcd):
    samples = discover(tiny_ahcd)
    assert len(samples) == 8
    dataset = AhcdDataset(samples)
    assert len(dataset) == 8
    image, target = dataset[0]
    assert image.shape == (1, 32, 32)
    assert image.dtype.is_floating_point
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    assert 0 <= int(target) < NUM_CLASSES
    assert dataset.class_counts() == {0: 2, 1: 2, 2: 2, 3: 2}


def test_discover_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover(tmp_path / "does_not_exist")


def test_augmentation_keeps_shape(tiny_ahcd):
    samples = discover(tiny_ahcd)
    dataset = AhcdDataset(samples, augment=True, seed=3)
    for index in range(len(dataset)):
        image, _ = dataset[index]
        assert image.shape == (1, 32, 32)
        assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
