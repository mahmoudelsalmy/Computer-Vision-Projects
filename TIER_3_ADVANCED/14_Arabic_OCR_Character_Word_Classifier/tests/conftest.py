"""Shared pytest fixtures. The tests never download or need the full dataset."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def draw_glyph(shape=(32, 32), seed=0) -> np.ndarray:
    """A small white blob on a black canvas, roughly the scale of an AHCD glyph."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros(shape, dtype=np.uint8)
    cy, cx = shape[0] // 2, shape[1] // 2
    cv2.ellipse(canvas, (cx, cy), (6, 8), 0, 0, 360, 255, -1)
    cv2.line(canvas, (cx - 8, cy + 6), (cx + 8, cy + 6), 255, 2)
    if rng.integers(0, 2):
        cv2.circle(canvas, (cx, cy - 12), 2, 255, -1)
    return canvas


@pytest.fixture
def tiny_ahcd(tmp_path):
    """Two PNGs per class for four classes, in the AHCD file-name format."""
    folder = tmp_path / "train"
    folder.mkdir()
    for label in (1, 2, 3, 4):
        for sample in range(2):
            image = draw_glyph(seed=label * 10 + sample)
            cv2.imwrite(str(folder / f"id_{label * 100 + sample}_label_{label}.png"), image)
    return folder
