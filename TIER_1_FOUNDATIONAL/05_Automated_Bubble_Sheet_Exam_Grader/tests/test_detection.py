"""Tests for sheet detection, orientation and rectification."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from bubblesheet import detect, synth, template


def rendered_sheet():
    return template.render(template.CANONICAL_WIDTH, template.CANONICAL_HEIGHT)


def marker_patch_extent(image: np.ndarray, centre, size: float) -> float:
    """Fraction of the marker's bounding box that is dark.

    A square marker fills its bounding box; the circular marker fills pi/4 of it.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cx, cy = (int(round(value)) for value in centre)
    half = int(round(size * 0.5))
    patch = gray[cy - half:cy + half, cx - half:cx + half]
    return float(np.count_nonzero(patch < 100)) / patch.size


def test_detects_four_markers_on_rendered_sheet():
    image = rendered_sheet()
    detection = detect.detect_sheet(image)
    assert detection.method == "markers"
    assert len(detection.markers) == 4
    assert detection.orientation == "resolved"
    assert detection.page_rotation_deg == 0


def test_detected_corners_are_close_to_the_printed_markers():
    image = rendered_sheet()
    detection = detect.detect_sheet(image)
    expected = np.array([marker["center"] for marker in template.layout()["markers"]], dtype=np.float32)
    errors = np.linalg.norm(detection.corners - expected, axis=1)
    assert errors.max() < 6.0


def test_rectification_output_has_canonical_size():
    image = rendered_sheet()
    detection = detect.detect_sheet(image)
    rectified = detect.rectify(image, detection.corners)
    assert rectified.shape == (template.CANONICAL_HEIGHT, template.CANONICAL_WIDTH, 3)


def test_rectification_restores_marker_positions():
    image = rendered_sheet()
    detection = detect.detect_sheet(image)
    rectified = detect.rectify(image, detection.corners)
    geometry = template.layout()
    for marker in geometry["markers"]:
        extent = marker_patch_extent(rectified, marker["center"], marker["size"])
        assert extent > 0.7


def test_sheet_is_detected_after_perspective_capture():
    rng = np.random.default_rng(3)
    marks, _ = synth.random_marks(rng)
    sheet = synth.fill_sheet(marks, rng=rng)
    captured = synth.simulate_capture(sheet, rng, corner_jitter=0.06)
    detection = detect.detect_sheet(captured)
    assert detection.method == "markers"
    rectified = detect.rectify(captured, detection.corners)
    assert rectified.shape == (template.CANONICAL_HEIGHT, template.CANONICAL_WIDTH, 3)


@pytest.mark.parametrize(
    "rotation,expected_degrees",
    [
        (cv2.ROTATE_180, 180),
        (cv2.ROTATE_90_CLOCKWISE, 90),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, 270),
    ],
)
def test_orientation_is_resolved_for_rotated_sheets(rotation, expected_degrees):
    sheet = rendered_sheet()
    rotated = cv2.rotate(sheet, rotation)
    detection = detect.detect_sheet(rotated)
    assert detection.orientation == "resolved"
    assert detection.page_rotation_deg == expected_degrees


def test_circular_marker_ends_up_bottom_left_after_rectification():
    sheet = rendered_sheet()
    rotated = cv2.rotate(sheet, cv2.ROTATE_180)
    detection = detect.detect_sheet(rotated)
    rectified = detect.rectify(rotated, detection.corners)
    geometry = template.layout()
    extents = {
        marker["name"]: marker_patch_extent(rectified, marker["center"], marker["size"])
        for marker in geometry["markers"]
    }
    assert extents["bottom_left"] < 0.90
    for name in ("top_left", "top_right", "bottom_right"):
        assert extents[name] > extents["bottom_left"] + 0.08


def test_manual_corners_are_used_when_supplied():
    image = rendered_sheet()
    expected = np.array([marker["center"] for marker in template.layout()["markers"]], dtype=np.float32)
    manual = [[expected[1][0], expected[1][1]], [expected[0][0], expected[0][1]],
              [expected[3][0], expected[3][1]], [expected[2][0], expected[2][1]]]
    detection = detect.detect_sheet(image, manual_corners=manual)
    assert detection.method == "manual"
    assert np.allclose(detection.corners[0], expected[0], atol=1.0)


def test_blank_page_raises_detection_error():
    blank = np.full((1200, 900, 3), 255, np.uint8)
    with pytest.raises(detect.SheetDetectionError):
        detect.detect_sheet(blank)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        detect.load_image(tmp_path / "absent.png")


def test_undecodable_file_raises_value_error(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        detect.load_image(broken)
