"""Shared fixtures: a tiny synthetic image folder, small enough to build in a test."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

CLASS_NAMES = ("Crop___healthy", "Crop___diseased", "Other_crop___healthy")
CLASS_COUNTS = (12, 9, 7)


def write_image(path, seed: int, size: int = 32) -> None:
    generator = np.random.default_rng(seed)
    array = generator.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


@pytest.fixture
def synthetic_root(tmp_path):
    """An ImageFolder-style tree with three classes of unequal size."""
    root = tmp_path / "images"
    for index, (name, count) in enumerate(zip(CLASS_NAMES, CLASS_COUNTS)):
        class_dir = root / name
        class_dir.mkdir(parents=True)
        for position in range(count):
            write_image(class_dir / f"{name}_{position:03d}.png", seed=index * 100 + position)
    return root


@pytest.fixture
def class_to_index():
    return {name: index for index, name in enumerate(CLASS_NAMES)}
