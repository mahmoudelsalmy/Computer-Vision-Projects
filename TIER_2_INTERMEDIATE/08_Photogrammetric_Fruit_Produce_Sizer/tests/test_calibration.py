"""Calibration tests: scale recovery, tilt handling, failure modes."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from conftest import MARKER_SIDE_MM, marker_image, tilted_scene
from src import calibration as calibration_module


def test_scale_recovery_from_known_marker():
    # 50 mm marker printed at 200 px wide, so one pixel is 0.25 mm.
    image = marker_image(px_per_mm=4.0, marker_pixels=200)
    calibration = calibration_module.calibrate_from_image(image)
    assert calibration.marker_type == "aruco"
    assert calibration.mm_per_px == pytest.approx(0.25, rel=0.01)
    assert calibration.tilt_deg == pytest.approx(0.0, abs=1.0)


def test_recovered_scale_times_marker_pixels_gives_the_marker_size():
    for pixels in (120, 300):
        calibration = calibration_module.calibrate_from_image(
            marker_image(marker_pixels=pixels, size_px=(900, 700), marker_origin_px=(80, 80))
        )
        assert calibration.mm_per_px * pixels == pytest.approx(MARKER_SIDE_MM, rel=0.02)


def test_plane_to_image_roundtrip():
    calibration = calibration_module.calibrate_from_image(marker_image())
    points_mm = np.array([[0.0, 0.0], [25.0, 25.0], [50.0, 10.0]], dtype=np.float64)
    image_points = calibration.plane_to_image(points_mm)
    back = calibration.image_to_plane(image_points)
    assert np.allclose(back, points_mm, atol=1e-6)


def test_marker_corners_are_recovered_in_marker_frame():
    calibration = calibration_module.calibrate_from_image(marker_image())
    corners_mm = calibration.image_to_plane(calibration.corners_px)
    expected = np.array(
        [[0, 0], [MARKER_SIDE_MM, 0], [MARKER_SIDE_MM, MARKER_SIDE_MM], [0, MARKER_SIDE_MM]],
        dtype=np.float64,
    )
    assert np.allclose(np.sort(corners_mm, axis=0), np.sort(expected, axis=0), atol=0.2)


def test_missing_marker_raises():
    blank = np.full((600, 800, 3), 190, np.uint8)
    with pytest.raises(calibration_module.CalibrationError):
        calibration_module.calibrate_from_image(blank)


def test_wrong_marker_id_raises():
    image = marker_image()
    with pytest.raises(calibration_module.CalibrationError):
        calibration_module.calibrate_from_image(image, marker_id=7)


def test_empty_image_raises():
    with pytest.raises(calibration_module.CalibrationError):
        calibration_module.calibrate_from_image(np.zeros((0, 0, 3), np.uint8))


def test_square_marker_detection():
    canvas = np.full((700, 900, 3), 225, np.uint8)
    cv2.rectangle(canvas, (150, 120), (450, 420), (18, 18, 18), -1)
    calibration = calibration_module.calibrate_from_image(
        canvas, marker="square", marker_side_mm=60.0
    )
    # 300 px across for 60 mm gives 0.2 mm per pixel.
    assert calibration.mm_per_px == pytest.approx(0.2, rel=0.02)
    assert calibration.marker_type == "square"


def test_manual_calibration_matches_detected_calibration():
    image = marker_image()
    detected = calibration_module.calibrate_from_image(image)
    manual = calibration_module.calibrate_manual(
        detected.corners_px.tolist(), MARKER_SIDE_MM, image.shape
    )
    assert manual.mm_per_px == pytest.approx(detected.mm_per_px, rel=1e-6)
    assert np.allclose(manual.homography, detected.homography)


def test_scalar_calibration_reports_expected_scale():
    calibration = calibration_module.scalar_calibration(100.0, 400.0, (600, 800))
    assert calibration.mm_per_px == pytest.approx(0.25)
    assert calibration.tilt_deg == 0.0
    assert calibration.marker_type == "scalar"


def test_tilt_is_estimated_from_geometry():
    image, truth = tilted_scene(tilt_deg=40.0, azimuth_deg=25.0)
    calibration = calibration_module.calibrate_from_image(image)
    assert calibration.tilt_deg == pytest.approx(40.0, abs=6.0)


def test_tilted_plane_rectifies_to_a_metric_view():
    image, truth = tilted_scene(tilt_deg=40.0, azimuth_deg=25.0, square_mm=60.0)
    calibration = calibration_module.calibrate_from_image(image)
    rectified, matrix, size, origin, px_per_mm = calibration.rectify(
        image, px_per_mm=4.0
    )
    # The reference marker must measure 50 mm across in the rectified image.
    marker_rect = calibration_module.detect_aruco_marker(rectified)
    assert marker_rect is not None
    sides = np.linalg.norm(np.roll(marker_rect, -1, axis=0) - marker_rect, axis=1)
    assert np.allclose(sides / px_per_mm, MARKER_SIDE_MM, atol=0.5)


def test_rectification_matrix_maps_rectified_pixels_to_input_pixels():
    image, _ = tilted_scene(tilt_deg=20.0)
    calibration = calibration_module.calibrate_from_image(image)
    rectified, matrix, size, origin, px_per_mm = calibration.rectify(image, px_per_mm=4.0)
    # The marker corner must land at the same place in both directions.
    corner_mm = np.array([[0.0, 0.0]])
    expected_px = calibration.plane_to_image(corner_mm)[0]
    rectified_px = (corner_mm - np.array(origin)) * px_per_mm
    mapped = cv2.perspectiveTransform(
        rectified_px.reshape(-1, 1, 2).astype(np.float64), matrix
    ).reshape(-1, 2)[0]
    assert np.allclose(mapped, expected_px, atol=0.5)


def test_max_output_px_reduces_resolution_instead_of_clipping():
    image, _ = tilted_scene(tilt_deg=50.0)
    calibration = calibration_module.calibrate_from_image(image)
    _, size, _, px_per_mm = calibration.rectification(image.shape, 6.0, max_output_px=800)
    assert max(size) <= 802
    assert px_per_mm < 6.0


def test_negative_pixel_density_is_rejected():
    calibration = calibration_module.calibrate_from_image(marker_image())
    with pytest.raises(ValueError):
        calibration.rectification((600, 800), px_per_mm=0.0)
