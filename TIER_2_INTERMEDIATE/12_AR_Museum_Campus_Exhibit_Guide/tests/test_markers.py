"""Tests for dictionary handling, detection and marker geometry."""

from __future__ import annotations

import numpy as np
import pytest

from ar_exhibit.markers import (
    MarkerDetector,
    MarkerDetection,
    get_dictionary,
    marker_object_points,
    to_gray,
)
from ar_exhibit.synthetic import (
    MarkerPlacement,
    SyntheticCamera,
    pose_facing_camera,
    project_points,
    render_scene,
)

from .conftest import MARKER_LENGTH, render_single_marker


def test_detects_single_marker_and_corners_match_projection(camera: SyntheticCamera):
    frame, rvec, tvec = render_single_marker(camera, marker_id=4, distance=0.6, yaw=15.0)
    detections = MarkerDetector().detect(frame)

    assert len(detections) == 1
    assert detections[0].marker_id == 4

    expected = project_points(
        marker_object_points(MARKER_LENGTH), rvec, tvec, camera.camera_matrix, camera.dist_coeffs
    )
    error = np.linalg.norm(detections[0].corners - expected, axis=1)
    assert error.max() < 2.0, f"corner error too large: {error}"


def test_detects_every_marker_in_a_multi_marker_frame(camera: SyntheticCamera):
    placements = [
        MarkerPlacement(marker_id, *pose_facing_camera(0.8, yaw_deg=angle, center=(offset, 0.0)))
        for marker_id, angle, offset in ((0, 0.0, -0.24), (1, 20.0, 0.0), (2, -20.0, 0.24))
    ]
    frame = render_scene(placements, camera, marker_length=MARKER_LENGTH, seed=5)

    detections = MarkerDetector().detect(frame)

    assert [detection.marker_id for detection in detections] == [0, 1, 2]


def test_no_markers_returns_empty_list(camera: SyntheticCamera):
    frame = np.full((480, 640, 3), 127, dtype=np.uint8)
    assert MarkerDetector().detect(frame) == []


def test_grayscale_and_colour_inputs_agree(camera: SyntheticCamera):
    frame, _, _ = render_single_marker(camera, distance=0.6)
    gray = to_gray(frame)
    detector = MarkerDetector()

    from_colour = detector.detect(frame)
    from_gray = detector.detect(gray)

    assert [item.marker_id for item in from_colour] == [item.marker_id for item in from_gray]
    assert np.allclose(from_colour[0].corners, from_gray[0].corners, atol=1.0)


def test_unknown_dictionary_is_rejected():
    with pytest.raises(ValueError, match="unknown ArUco dictionary"):
        get_dictionary("DICT_NOT_A_DICTIONARY")


def test_invalid_images_are_rejected():
    detector = MarkerDetector()
    with pytest.raises(ValueError, match="empty"):
        detector.detect(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detector.detect(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="unsupported image shape"):
        detector.detect(np.zeros((10, 10, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="numpy array"):
        detector.detect([[0, 1], [2, 3]])


def test_object_points_are_centred_and_ordered():
    points = marker_object_points(0.2)

    assert points.shape == (4, 3)
    assert np.allclose(points[:, 2], 0.0)
    assert np.allclose(points.mean(axis=0), 0.0)
    # top-left, top-right, bottom-right, bottom-left with y up
    assert points[0][0] < 0 < points[1][0]
    assert points[0][1] > 0 > points[3][1]
    assert np.isclose(np.linalg.norm(points[1] - points[0]), 0.2)


@pytest.mark.parametrize("length", [0.0, -0.1, float("nan"), float("inf"), "0.15", None])
def test_object_points_reject_bad_lengths(length):
    with pytest.raises(ValueError):
        marker_object_points(length)


def test_detection_geometry_helpers():
    detection = MarkerDetection(
        marker_id=3,
        corners=np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]], dtype=np.float32),
    )

    assert np.allclose(detection.centroid(), [15.0, 15.0])
    assert np.isclose(detection.side_length_px(), 10.0)


def test_detector_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        MarkerDetector(min_marker_perimeter_rate=0.0)
    with pytest.raises(ValueError):
        MarkerDetector(adaptive_threshold_window=1)
    with pytest.raises(ValueError):
        MarkerDetector(min_marker_distance_rate=1.5)
