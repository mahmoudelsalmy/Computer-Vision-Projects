"""Synthetic parking-lot frames used by the tests.

The frames are drawn from scratch so the tests never need the downloaded
dataset: one bay holds a car-shaped, low-texture blob, the other is empty and
keeps the painted outline and asphalt texture of a vacant bay.
"""

from __future__ import annotations

import cv2
import numpy as np

FRAME_HEIGHT = 240
FRAME_WIDTH = 320
OCCUPIED_BAY = [(20, 60), (140, 60), (140, 200), (20, 200)]
EMPTY_BAY = [(170, 60), (300, 60), (300, 200), (170, 200)]


def make_frame(occupied: bool, empty: bool = True, noise: int = 4,
               seed: int = 0) -> np.ndarray:
    """Draw a two-bay frame; ``occupied`` and ``empty`` select the bay states."""
    rng = np.random.default_rng(seed)
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 118, dtype=np.uint8)
    frame = cv2.add(frame, rng.integers(-noise, noise + 1, frame.shape, dtype=np.int16).astype(np.uint8))
    _draw_bay(frame, OCCUPIED_BAY, occupied)
    _draw_bay(frame, EMPTY_BAY, not empty)
    return frame


def _draw_bay(frame: np.ndarray, polygon: list[tuple[int, int]], occupied: bool) -> None:
    points = np.array(polygon, dtype=np.int32)
    if occupied:
        # A parked car: dark body panel with a smooth interior, so the bay keeps
        # only the outline of its own paint mark.
        cv2.rectangle(frame, (points[0][0] + 8, points[0][1] + 10),
                      (points[2][0] - 8, points[2][1] - 10), (45, 45, 50), -1)
        cv2.rectangle(frame, (points[0][0] + 26, points[0][1] + 30),
                      (points[2][0] - 26, points[2][1] - 34), (120, 130, 140), -1)
    else:
        # An empty bay: bright paint marks on textured asphalt.
        cv2.polylines(frame, [points], True, (235, 235, 235), 3)
        cv2.line(frame, (points[0][0] + 30, points[0][1] + 20),
                 (points[0][0] + 40, points[2][1] - 20), (220, 220, 220), 2)
        cv2.line(frame, (points[1][0] - 60, points[1][1] + 30),
                 (points[1][0] - 50, points[2][1] - 30), (210, 210, 210), 2)


def make_sequence(states: list[bool], noise: int = 4) -> list[np.ndarray]:
    """One frame per entry of ``states``, each showing the occupied-bay state."""
    return [make_frame(occupied=state, seed=index, noise=noise)
            for index, state in enumerate(states)]
