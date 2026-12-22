"""Checkpoint save and load, plus behaviour on unreadable input."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from src import cnn, data, splits


def test_model_checkpoint_round_trip(tmp_path):
    model = cnn.build_model(3, pretrained=False)
    model.eval()
    inputs = torch.randn(2, 3, 64, 64)

    with torch.no_grad():
        before = model(inputs)

    path = tmp_path / "model.pt"
    torch.save(
        {"state_dict": model.state_dict(), "classes": ["a", "b", "c"], "size": 64},
        path,
    )
    restored, payload = cnn.load_checkpoint(str(path))

    assert payload["classes"] == ["a", "b", "c"]
    assert payload["size"] == 64
    with torch.no_grad():
        after = restored(inputs)
    assert torch.allclose(before, after, atol=1e-6)


def test_load_checkpoint_restores_the_same_parameter_count(tmp_path):
    model = cnn.build_model(5, pretrained=False)
    path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "classes": list("abcde"), "size": 32}, path)
    restored, _ = cnn.load_checkpoint(str(path))
    original = sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for p in restored.parameters()) == original


def test_missing_image_raises_with_the_path(tmp_path):
    missing = tmp_path / "absent.png"
    with pytest.raises(data.ImageLoadError) as error:
        data.load_rgb(str(missing))
    assert "absent.png" in str(error.value)


def test_corrupt_image_raises_with_the_path(tmp_path):
    corrupt = tmp_path / "broken.jpg"
    corrupt.write_bytes(b"this is not a JPEG file")
    with pytest.raises(data.ImageLoadError) as error:
        data.load_rgb(str(corrupt))
    assert "broken.jpg" in str(error.value)


def test_dataset_propagates_an_unreadable_image(synthetic_root, class_to_index):
    broken = synthetic_root / "Crop___healthy" / "broken.png"
    broken.write_bytes(b"not an image")

    dataset = data.ManifestDataset(
        [{"class_name": "Crop___healthy", "split": "train", "path": "Crop___healthy/broken.png"}],
        str(synthetic_root.parent),
        "images",
        class_to_index,
    )
    with pytest.raises(data.ImageLoadError):
        dataset[0]


def test_dataset_supports_a_generated_root_override(tmp_path, class_to_index):
    from PIL import Image
    generated = tmp_path / "generated"
    generated.mkdir()
    Image.fromarray(np.full((16, 16, 3), 127, dtype=np.uint8)).save(generated / "sample.png")
    dataset = data.ManifestDataset(
        [{"class_name": "Crop___healthy", "split": "train", "path": "sample.png",
          "root_override": str(generated)}],
        str(tmp_path / "unused"), "color", class_to_index,
        transform=lambda value: torch.from_numpy(np.asarray(value).copy()).permute(2, 0, 1),
    )
    tensor, label = dataset[0]
    assert tensor.shape == (3, 16, 16)
    assert label == class_to_index["Crop___healthy"]


def test_dataset_length_matches_the_manifest(synthetic_root, class_to_index):
    classes, _ = splits.scan_class_dirs(str(synthetic_root))
    records = splits.build_split(classes, seed=2)
    dataset = data.ManifestDataset(
        records, str(synthetic_root.parent), "images", class_to_index
    )
    assert len(dataset) == len(records)


def test_unknown_class_in_a_manifest_is_rejected(synthetic_root, class_to_index):
    with pytest.raises(KeyError):
        data.ManifestDataset(
            [{"class_name": "Unseen___class", "split": "train", "path": "x/y.png"}],
            str(synthetic_root.parent),
            "images",
            class_to_index,
        )


def test_leaf_mask_selects_the_bright_region():
    segmented = np.zeros((10, 10, 3), dtype=np.uint8)
    segmented[3:7, 3:7] = 200
    mask = data.leaf_mask(segmented)
    assert mask.dtype == bool
    assert mask[5, 5]
    assert not mask[0, 0]
    assert mask.sum() > 16  # the rim grows the region
