import numpy as np
import pytest

from src.main import detect_lanes, region_mask


def test_region_mask_has_expected_shape_and_binary_values():
    mask = region_mask((100, 200, 3))
    assert mask.shape == (100, 200)
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[99, 100] == 255
    assert mask[0, 0] == 0


def test_detect_lanes_returns_overlay_and_roi_edges():
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    overlay, edges = detect_lanes(frame)
    assert overlay.shape == frame.shape
    assert overlay.dtype == np.uint8
    assert edges.shape == frame.shape[:2]
    assert edges.dtype == np.uint8


@pytest.mark.parametrize("frame", [
    np.zeros((20, 20), dtype=np.uint8),
    np.zeros((20, 20, 4), dtype=np.uint8),
    np.array([], dtype=np.uint8),
])
def test_detect_lanes_rejects_invalid_frame(frame):
    with pytest.raises(ValueError):
        detect_lanes(frame)


def test_detect_lanes_rejects_invalid_canny_thresholds():
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        detect_lanes(frame, canny_low=150, canny_high=50)


def test_region_mask_rejects_tiny_dimensions():
    with pytest.raises(ValueError):
        region_mask((1, 20, 3))
