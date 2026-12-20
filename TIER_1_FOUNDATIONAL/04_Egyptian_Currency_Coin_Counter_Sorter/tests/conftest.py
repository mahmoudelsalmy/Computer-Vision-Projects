"""Shared fixtures: put src on the path and render synthetic coins.

Nothing here reads the downloaded datasets; every test builds its own image.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def render_coin(
    image: np.ndarray,
    center: tuple,
    radius: int,
    coin_color: tuple = (90, 90, 95),
    background: tuple = (200, 200, 200),
) -> np.ndarray:
    """Draw one flat coin on ``image`` and return it."""
    cv2.circle(image, center, radius, coin_color, -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, (40, 40, 40), 2, cv2.LINE_AA)
    return image


def make_scene(size: int = 480, coins=((240, 240, 70),), background: tuple = (200, 200, 200)):
    """Render a plain scene with the given ``(x, y, radius)`` coins."""
    image = np.full((size, size, 3), background, dtype=np.uint8)
    for x, y, radius in coins:
        render_coin(image, (x, y), radius)
    return image


@pytest.fixture
def single_coin_image():
    return make_scene(size=480, coins=((240, 240, 70),))


@pytest.fixture
def two_coin_image():
    return make_scene(size=560, coins=((160, 280, 60), (400, 280, 60)))


@pytest.fixture
def blank_image():
    return np.full((320, 320, 3), 190, dtype=np.uint8)


@pytest.fixture
def config_path():
    return PROJECT_ROOT / "data" / "coin_sizes.json"
