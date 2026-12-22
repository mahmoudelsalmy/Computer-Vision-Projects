"""Tests for court detection, including the cases where it should refuse."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import court
import detect
import geometry
import render
import synth


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_detection_recovers_the_court_on_a_synthetic_frame(seed):
    scene = synth.render_scene(seed, difficulty="easy")
    detection = detect.detect_court(scene.image)
    assert detection is not None
    truth = geometry.order_corners(scene.gt_corners)
    error = np.linalg.norm(geometry.order_corners(detection.corners) - truth, axis=1).mean()
    assert error < 8.0, f"mean corner error {error:.2f} px"
    assert detection.method == "automatic"
    assert detection.template_score > 0.5


def test_balanced_line_subset_preserves_a_weaker_second_direction():
    lines = [
        detect.line_utils.Line(theta=0.02 + i * 0.001, rho=float(i * 10),
                               support=float(500 - i))
        for i in range(12)
    ] + [
        detect.line_utils.Line(theta=np.pi / 2 + i * 0.001, rho=float(i * 12),
                               support=float(90 - i))
        for i in range(4)
    ]
    selected = detect.balanced_line_subset(lines, max_lines=8)
    first_family = sum(abs(line.theta) < 0.2 for line in selected)
    second_family = sum(abs(line.theta - np.pi / 2) < 0.2 for line in selected)
    assert len(selected) == 8
    assert first_family >= 3
    assert second_family >= 3


def test_balanced_line_subset_rejects_invalid_budget():
    with pytest.raises(ValueError):
        detect.balanced_line_subset([], max_lines=0)


def test_detection_returns_none_when_there_are_no_lines():
    image = np.full((480, 640, 3), 70, dtype=np.uint8)
    image += np.random.default_rng(0).integers(0, 6, image.shape, dtype=np.uint8)
    assert detect.detect_court(image) is None


def test_balanced_line_selection_keeps_an_easy_synthetic_court_detectable():
    scene = synth.render_scene(808, difficulty="easy")
    detection = detect.detect_court(scene.image, line_selection="balanced")
    assert detection is not None


def test_detection_returns_none_on_pure_noise():
    noise = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert detect.detect_court(noise) is None


def test_detection_rejects_empty_image():
    with pytest.raises(ValueError):
        detect.detect_court(np.zeros((0, 0, 3), dtype=np.uint8))


def test_manual_corners_produce_the_same_topdown_geometry():
    scene = synth.render_scene(404, difficulty="easy")
    manual = detect.detection_from_corners(scene.gt_corners, scene.image.shape[:2])
    assert manual.method == "manual"
    topdown = render.render_topdown(scene.image, manual.homography)
    width, height = court.canvas_size()
    assert topdown.shape[:2] == (height, width)


def test_manual_corners_reject_a_degenerate_set():
    with pytest.raises(geometry.CourtGeometryError):
        detect.detection_from_corners([[0, 0], [10, 0], [20, 0], [30, 0]], (720, 1280))
    with pytest.raises(geometry.CourtGeometryError):
        detect.detection_from_corners([[5, 5], [5, 5], [5, 5], [5, 5]], (720, 1280))


def test_detection_falls_back_when_the_court_is_cropped_away():
    scene = synth.render_scene(505, difficulty="easy")
    cropped = scene.image[:120, :, :]
    assert detect.detect_court(cropped) is None


def test_topdown_view_has_the_court_aspect_ratio():
    scene = synth.render_scene(606, difficulty="medium")
    detection = detect.detect_court(scene.image)
    assert detection is not None
    topdown = render.render_topdown(scene.image, detection.homography)
    height, width = topdown.shape[:2]
    assert width / height == pytest.approx(court.ASPECT_RATIO, rel=0.01)


def test_detection_survives_a_resized_frame():
    scene = synth.render_scene(707, difficulty="easy")
    small = cv2.resize(scene.image, None, fx=0.75, fy=0.75)
    detection = detect.detect_court(small)
    assert detection is not None
    scaled_truth = scene.gt_corners * 0.75
    error = np.linalg.norm(geometry.order_corners(detection.corners)
                           - geometry.order_corners(scaled_truth), axis=1).mean()
    assert error < 10.0
