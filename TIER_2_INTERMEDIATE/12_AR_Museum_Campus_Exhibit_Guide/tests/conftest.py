"""Shared pytest configuration: make ``src`` importable and provide fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ar_exhibit.calibration import CameraIntrinsics  # noqa: E402
from ar_exhibit.synthetic import (  # noqa: E402
    MarkerPlacement,
    SyntheticCamera,
    pose_facing_camera,
    render_scene,
)

MARKER_LENGTH = 0.15


@pytest.fixture
def camera() -> SyntheticCamera:
    """A small camera that keeps the tests fast."""
    return SyntheticCamera.default(640, 480, 600.0)


@pytest.fixture
def intrinsics(camera: SyntheticCamera) -> CameraIntrinsics:
    """The true intrinsics of the test camera, as the pipeline would load them."""
    return camera.intrinsics()


def render_single_marker(
    camera: SyntheticCamera,
    marker_id: int = 0,
    distance: float = 0.7,
    yaw: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    marker_length: float = MARKER_LENGTH,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one marker and return the frame with its ground-truth pose."""
    rvec, tvec = pose_facing_camera(distance, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
    frame = render_scene(
        [MarkerPlacement(marker_id, rvec, tvec)],
        camera,
        marker_length=marker_length,
        seed=seed,
        noise_sigma=1.0,
        blur_sigma=0.4,
    )
    return frame, rvec, tvec
