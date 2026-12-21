"""Synthetic images and transforms used by the tests (no external files)."""

from __future__ import annotations

import cv2
import numpy as np


def textured_scene(width: int = 1000, height: int = 700, seed: int = 0) -> np.ndarray:
    """Render a deterministic, high-detail image with plenty of ORB corners."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 200, size=(8, 12, 3), dtype=np.uint8)
    image = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)

    for _ in range(240):
        colour = tuple(int(value) for value in rng.integers(0, 256, 3))
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            half_w = int(rng.integers(4, 60))
            half_h = int(rng.integers(4, 60))
            cv2.rectangle(image, (x, y), (min(width - 1, x + half_w), min(height - 1, y + half_h)), colour, -1)
        elif kind == 1:
            cv2.circle(image, (x, y), int(rng.integers(3, 35)), colour, -1)
        else:
            dx = int(rng.integers(-140, 140))
            dy = int(rng.integers(-140, 140))
            cv2.line(image, (x, y), (x + dx, y + dy), colour, int(rng.integers(1, 4)))

    for _ in range(40):
        x = int(rng.integers(0, width - 40))
        y = int(rng.integers(20, height - 10))
        text = str(int(rng.integers(0, 9999)))
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.4, 0.9), (250, 250, 250), 1)

    image = cv2.GaussianBlur(image, (3, 3), 0)
    noise = rng.normal(0.0, 3.0, size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def crop(scene: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Return a hard crop of a scene."""
    return scene[y : y + height, x : x + width].copy()


def rotation_matrix(angle_deg: float, centre: tuple[float, float]) -> np.ndarray:
    """3x3 rotation by ``angle_deg`` about ``centre``."""
    angle = np.deg2rad(angle_deg)
    cos, sin = np.cos(angle), np.sin(angle)
    cx, cy = centre
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    back = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    return back @ rotation @ to_origin


def translation_matrix(dx: float, dy: float) -> np.ndarray:
    """3x3 translation."""
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]])


def warp(image: np.ndarray, matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    """Warp an image with a homography into a fixed output size."""
    return cv2.warpPerspective(
        image,
        np.asarray(matrix, dtype=np.float64),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
