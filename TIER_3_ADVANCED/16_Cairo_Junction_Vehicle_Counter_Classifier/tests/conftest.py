"""Shared fixtures: synthetic clips, so the tests never need the real dataset."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

WIDTH, HEIGHT = 320, 240
BACKGROUND = 120


def make_frame(boxes=()) -> np.ndarray:
    """A plain grey frame with filled rectangles drawn on it."""
    frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (240, 240, 240), -1)
    return frame


def moving_vehicle_frames(
    start_y: int = 215,
    end_y: int = 95,
    step: int = 4,
    x: int = 140,
    w: int = 34,
    h: int = 24,
    warmup: int = 15,
):
    """Frames of one bright box moving upwards, i.e. away from the camera.

    The first ``warmup`` frames are empty: the background model needs a dozen
    frames of static scene before a moving box is segmented reliably, exactly
    as on the real footage.
    """
    frames = [make_frame() for _ in range(warmup)]
    for y in range(start_y, end_y, -step):
        frames.append(make_frame([(x, y, w, h)]))
    return frames


def write_clip(path, frames, fps: float = 10.0) -> str:
    """Write frames to a Motion-JPEG AVI so OpenCV can read them back."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write MJPG video in this environment")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return str(path)


@pytest.fixture()
def vehicle_clip(tmp_path):
    """One vehicle crossing a line placed at 70% of the frame height."""
    path = tmp_path / "synthetic_crossing.avi"
    return write_clip(path, moving_vehicle_frames())


@pytest.fixture()
def static_clip(tmp_path):
    """A clip with no moving object at all."""
    path = tmp_path / "synthetic_static.avi"
    return write_clip(path, [make_frame([(140, 190, 34, 24)])] * 20)
