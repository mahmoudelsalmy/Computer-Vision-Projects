import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import (  # noqa: E402
    order_points,
    parse_manual_corners,
    perspective_warp,
    scan_document,
    _write_image,
)


def synthetic_page():
    canvas = np.full((700, 900, 3), 35, dtype=np.uint8)
    page = np.full((500, 350, 3), 245, dtype=np.uint8)
    cv2.putText(page, "SAMPLE DOCUMENT", (35, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (20, 20, 20), 2)
    cv2.putText(page, "Computer Vision Test", (35, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (20, 20, 20), 1)
    source = np.float32([[0, 0], [349, 0], [349, 499], [0, 499]])
    target = np.float32([[180, 90], [620, 125], [590, 620], [145, 580]])
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(page, transform, (900, 700))
    mask = cv2.warpPerspective(np.full((500, 350), 255, np.uint8), transform, (900, 700))
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_order_points_returns_unique_points_in_expected_order():
    points = order_points([[100, 100], [500, 120], [480, 600], [80, 580]])
    assert points.shape == (4, 2)
    assert np.allclose(points[0], [100, 100])
    assert np.allclose(points[1], [500, 120])
    assert np.allclose(points[2], [480, 600])
    assert np.allclose(points[3], [80, 580])


def test_manual_perspective_warp_returns_nonempty_image():
    image = synthetic_page()
    corners = np.float32([[180, 90], [620, 125], [590, 620], [145, 580]])
    result = perspective_warp(image, corners)
    assert result.size > 0
    assert result.shape[0] > 400
    assert result.shape[1] > 300


def test_auto_scan_finds_synthetic_document():
    color, binary, debug, corners = scan_document(synthetic_page(), debug=True)
    assert color.size > 0
    assert binary.ndim == 2
    assert len(corners) == 4
    assert "edges" in debug
    assert "detected_corners" in debug


@pytest.mark.parametrize("image", [None, np.empty((0, 0, 3), np.uint8),
                                   np.zeros((10, 10), np.uint8),
                                   np.zeros((10, 10, 4), np.uint8),
                                   np.zeros((1, 10, 3), np.uint8),
                                   np.zeros((10, 10, 3), np.float32)])
def test_scan_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        scan_document(image)


@pytest.mark.parametrize("points", [
    [[0, 0], [1, 1], [2, 2], [3, 3]],  # collinear
    [[0, 0], [10, 0], [5, 5], [0, 10]],  # one point lies inside
    [[0, 0], [10, 0], [10, 10], [10, 10]],  # duplicate
    [[0, 0], [10, 0], [float("nan"), 10], [0, 10]],
    [[0, 0], [10, 0], [10, 10]],  # wrong count
])
def test_order_points_rejects_degenerate_or_malformed_quadrilaterals(points):
    with pytest.raises(ValueError):
        order_points(points)


@pytest.mark.parametrize("value", [
    "1,2;3,4;5,6",
    "1,2;3,4;5,6;7",
    "1,2;3,4;5,6;nan,8",
    "1,2;3,4;3,4;1,2",
])
def test_manual_corner_parser_rejects_malformed_or_degenerate_input(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_manual_corners(value)


def test_manual_corners_outside_image_bounds_are_rejected():
    image = synthetic_page()
    corners = np.float32([[-1, 20], [100, 20], [100, 150], [-1, 150]])
    with pytest.raises(ValueError, match="bounds"):
        scan_document(image, manual_corners=corners)


def test_perspective_warp_rejects_output_over_configured_dimension():
    image = synthetic_page()
    corners = np.float32([[180, 90], [620, 125], [590, 620], [145, 580]])
    with pytest.raises(ValueError, match="safety limit"):
        perspective_warp(image, corners, max_output_dim=200)


def test_perspective_warp_rejects_output_over_configured_pixel_count():
    image = synthetic_page()
    corners = np.float32([[180, 90], [620, 125], [590, 620], [145, 580]])
    with pytest.raises(ValueError, match="safety limit"):
        perspective_warp(image, corners, max_output_pixels=10_000)


def test_perspective_warp_rejects_invalid_safety_limits():
    image = synthetic_page()
    corners = np.float32([[180, 90], [620, 125], [590, 620], [145, 580]])
    with pytest.raises(ValueError, match="max_output_dim"):
        perspective_warp(image, corners, max_output_dim=1)


def test_no_document_image_reports_detection_failure():
    blank = np.full((480, 640, 3), 127, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Could not find"):
        scan_document(blank)


def test_blurred_document_input_does_not_crash():
    blurred = cv2.GaussianBlur(synthetic_page(), (31, 31), 0)
    try:
        color, binary, _, _ = scan_document(blurred)
    except RuntimeError:
        # A heavily blurred boundary may not be detectable; failure is explicit.
        return
    assert color.size > 0
    assert binary.ndim == 2


def test_write_image_raises_when_opencv_write_fails(tmp_path, monkeypatch):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "imwrite", lambda *_args, **_kwargs: False)
    with pytest.raises(OSError, match="Could not write output image"):
        _write_image(tmp_path / "failed.png", image)



@pytest.mark.parametrize("points", [
    # A page rotated clockwise and counter-clockwise relative to the image axes.
    [[210, 80], [540, 230], [390, 560], [60, 410]],
    [[120, 260], [430, 90], [600, 400], [290, 570]],
    # A steeply tilted page where the top-left corner is not the leftmost point.
    [[330, 45], [610, 360], [300, 620], [20, 305]],
])
def test_order_points_keeps_rotated_quadrilaterals_convex_for_any_input_order(points):
    expected_area = abs(cv2.contourArea(np.asarray(points, dtype=np.float32)))
    for permutation in (points, points[1:] + points[:1],
                        [points[2], points[0], points[3], points[1]]):
        ordered = order_points(permutation)
        assert ordered.shape == (4, 2)
        assert len(np.unique(ordered, axis=0)) == 4
        assert abs(cv2.contourArea(ordered)) == pytest.approx(expected_area)
        edges = np.roll(ordered, -1, axis=0) - ordered
        crosses = (edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1]
                   - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0])
        assert np.all(crosses > 0) or np.all(crosses < 0)
