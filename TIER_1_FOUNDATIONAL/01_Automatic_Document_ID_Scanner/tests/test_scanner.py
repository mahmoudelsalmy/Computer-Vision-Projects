import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import order_points, perspective_warp, scan_document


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
    assert np.allclose(points[2], [480, 600])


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
