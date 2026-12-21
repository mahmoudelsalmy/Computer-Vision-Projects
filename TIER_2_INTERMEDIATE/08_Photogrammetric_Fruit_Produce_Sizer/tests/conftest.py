"""Shared helpers for the test suite.

Every test builds its own images in memory or in ``tmp_path``; no test depends on
a file that ships with the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import calibration as calibration_module  # noqa: E402

MARKER_SIDE_MM = 50.0


def make_marker(pixels: int = 200, marker_id: int = 0) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)


def marker_image(
    px_per_mm: float = 4.0,
    marker_pixels: int = 200,
    size_px=(1200, 900),
    marker_origin_px=(100, 100),
) -> np.ndarray:
    """A light background with one printed ArUco marker at a known scale."""
    width, height = size_px
    canvas = np.full((height, width), 205, np.uint8)
    marker = make_marker(marker_pixels)
    x0, y0 = marker_origin_px
    canvas[y0:y0 + marker_pixels, x0:x0 + marker_pixels] = marker
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def metric_canvas(
    width_mm: float = 200.0,
    height_mm: float = 150.0,
    px_per_mm: float = 4.0,
    background=(200, 200, 200),
) -> np.ndarray:
    """An image in which one pixel is ``1 / px_per_mm`` millimetres."""
    width = int(round(width_mm * px_per_mm))
    height = int(round(height_mm * px_per_mm))
    return np.full((height, width, 3), background, np.uint8)


def draw_rectangle_mm(
    canvas: np.ndarray,
    centre_mm,
    width_mm: float,
    height_mm: float,
    angle_deg: float = 0.0,
    colour_bgr=(40, 190, 220),
    px_per_mm: float = 4.0,
) -> None:
    centre_px = (int(round(centre_mm[0] * px_per_mm)), int(round(centre_mm[1] * px_per_mm)))
    box = cv2.boxPoints(
        (centre_px, (width_mm * px_per_mm, height_mm * px_per_mm), angle_deg)
    )
    cv2.fillConvexPoly(canvas, np.round(box).astype(np.int32), colour_bgr)


def draw_ellipse_mm(
    canvas: np.ndarray,
    centre_mm,
    major_mm: float,
    minor_mm: float,
    angle_deg: float = 0.0,
    colour_bgr=(40, 190, 220),
    px_per_mm: float = 4.0,
) -> None:
    centre_px = (int(round(centre_mm[0] * px_per_mm)), int(round(centre_mm[1] * px_per_mm)))
    axes = (int(round(major_mm * 0.5 * px_per_mm)), int(round(minor_mm * 0.5 * px_per_mm)))
    cv2.ellipse(canvas, centre_px, axes, angle_deg, 0, 360, colour_bgr, -1)


def tilted_scene(
    square_mm: float = 60.0,
    marker_mm: float = MARKER_SIDE_MM,
    tilt_deg: float = 40.0,
    azimuth_deg: float = 25.0,
    image_size=(1000, 750),
    world_mm=(300.0, 225.0),
    world_ppm: float = 6.0,
) -> tuple:
    """A plane holding a marker and one square, projected with a known pose.

    Returns ``(image, calibration_truth)`` where the truth holds the projected
    marker corners and the true square side in millimetres.
    """
    world_w, world_h = world_mm
    canvas = np.full(
        (int(world_h * world_ppm), int(world_w * world_ppm), 3), 205, np.uint8
    )
    width, height = image_size
    focal = 1.1 * width
    intrinsics = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]
    )
    tilt = np.radians(tilt_deg)
    azimuth = np.radians(azimuth_deg)
    about_z = np.array(
        [
            [np.cos(azimuth), -np.sin(azimuth), 0.0],
            [np.sin(azimuth), np.cos(azimuth), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    about_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    rotation = about_z @ about_x
    centre = np.array([world_w / 2.0, world_h / 2.0, 0.0])
    distance = (world_w * focal) / (0.78 * width)
    column = np.array([0.0, 0.0, distance]) - rotation @ centre
    homography = intrinsics @ np.column_stack([rotation[:, 0], rotation[:, 1], column])
    homography /= homography[2, 2]

    def _project(points):
        return cv2.perspectiveTransform(
            np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), homography
        ).reshape(-1, 2)

    marker_px = int(round(marker_mm * world_ppm))
    marker = make_marker(marker_px)
    marker_x, marker_y = 20.0, 20.0
    for candidate in ((20.0, 20.0), (20.0, 80.0), (70.0, 20.0), (70.0, 80.0), (20.0, 130.0)):
        quad = np.array(
            [[candidate[0], candidate[1]], [candidate[0] + marker_mm, candidate[1]],
             [candidate[0] + marker_mm, candidate[1] + marker_mm],
             [candidate[0], candidate[1] + marker_mm]]
        )
        projected_candidate = _project(quad)
        if (
            projected_candidate[:, 0].min() > 25
            and projected_candidate[:, 0].max() < width - 25
            and projected_candidate[:, 1].min() > 25
            and projected_candidate[:, 1].max() < height - 25
        ):
            marker_x, marker_y = candidate
            break
    x0 = int(round(marker_x * world_ppm))
    y0 = int(round(marker_y * world_ppm))
    canvas[y0:y0 + marker_px, x0:x0 + marker_px] = marker[:, :, np.newaxis]
    square_centre = (170.0, 120.0)
    half = square_mm * 0.5
    top_left = (
        int(round((square_centre[0] - half) * world_ppm)),
        int(round((square_centre[1] - half) * world_ppm)),
    )
    bottom_right = (
        int(round((square_centre[0] + half) * world_ppm)),
        int(round((square_centre[1] + half) * world_ppm)),
    )
    cv2.rectangle(canvas, top_left, bottom_right, (40, 190, 220), -1)

    world_px_to_mm = np.diag([1.0 / world_ppm, 1.0 / world_ppm, 1.0])
    image = cv2.warpPerspective(
        canvas, homography @ world_px_to_mm, image_size, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=0.8)

    marker_corners_world = np.array(
        [
            [marker_x, marker_y],
            [marker_x + marker_mm, marker_y],
            [marker_x + marker_mm, marker_y + marker_mm],
            [marker_x, marker_y + marker_mm],
        ],
        dtype=np.float64,
    )
    projected = cv2.perspectiveTransform(
        marker_corners_world.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    truth = {
        "marker_corners_px": projected,
        "marker_origin_mm": (marker_x, marker_y),
        "square_centre_mm": square_centre,
        "square_side_mm": square_mm,
        "homography": homography,
    }
    return image, truth


@pytest.fixture
def marker_calibration() -> calibration_module.Calibration:
    image = marker_image()
    return calibration_module.calibrate_from_image(image)
