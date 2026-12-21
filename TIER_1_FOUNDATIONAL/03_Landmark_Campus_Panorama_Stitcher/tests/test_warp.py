"""Tests for canvas geometry, warping and seam blending."""

import numpy as np
import pytest

from src.homography import translation_matrix
from src.warp import (
    Canvas,
    blend,
    blend_feather,
    blend_multiband,
    canvas_homography,
    compute_canvas,
    crop_to_content,
    to_uint8,
    warp_image,
)


def _constant(value, width, height):
    return np.full((height, width, 3), value, dtype=np.uint8)


def _overlapping_pair():
    """Two constant views that overlap between columns 80 and 119."""
    width, height = 200, 100
    left = np.zeros((height, width, 3), dtype=np.float32)
    left[:, :120] = 100.0
    right = np.zeros((height, width, 3), dtype=np.float32)
    right[:, 80:] = 200.0
    left_mask = np.zeros((height, width), dtype=np.float32)
    left_mask[:, :120] = 1.0
    right_mask = np.zeros((height, width), dtype=np.float32)
    right_mask[:, 80:] = 1.0
    return [left, right], [left_mask, right_mask]


def test_canvas_grows_when_second_image_sits_to_the_right():
    canvas = compute_canvas([np.eye(3), translation_matrix(50, 30)], [(200, 100), (200, 100)])
    assert (canvas.width, canvas.height) == (250, 130)
    assert (canvas.offset_x, canvas.offset_y) == (0, 0)


def test_canvas_offset_is_negative_when_second_image_sits_left_and_above():
    canvas = compute_canvas([np.eye(3), translation_matrix(-80, -40)], [(200, 100), (200, 100)])
    assert (canvas.width, canvas.height) == (280, 140)
    assert (canvas.offset_x, canvas.offset_y) == (-80, -40)


def test_canvas_offset_moves_content_to_positive_coordinates():
    canvas = compute_canvas([np.eye(3), translation_matrix(-80, -40)], [(200, 100), (200, 100)])
    assert canvas_homography(np.eye(3), canvas)[0, 2] == 80
    assert canvas_homography(np.eye(3), canvas)[1, 2] == 40


def test_canvas_grows_with_rotation():
    angle = np.deg2rad(10.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    canvas = compute_canvas([np.eye(3), rotation], [(200, 100), (200, 100)])
    assert canvas.width > 200
    assert canvas.height > 100


def test_warp_places_pixels_at_the_offset_position():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    image[10:20, 10:20] = 255
    canvas = Canvas(width=120, height=90, offset_x=-20, offset_y=-10)
    warped, mask = warp_image(image, np.eye(3), canvas)

    assert warped.shape == (90, 120, 3)
    assert mask.shape == (90, 120)
    assert mask.sum() > 0
    # The marker block originally at (10..20, 10..20) lands at (30..40, 20..30).
    assert warped[25, 35, 0] > 200
    assert warped[5, 5, 0] == 0


def test_feather_blending_removes_the_hard_seam():
    warps, masks = _overlapping_pair()
    blended = blend_feather(warps, masks)[:, :, 0]

    row = blended[50]
    assert row[0] == pytest.approx(100.0, abs=1.0)
    assert row[-1] == pytest.approx(200.0, abs=1.0)
    assert np.abs(np.diff(row)).max() < 20.0, "the overlap should ramp, not step"
    overlap = row[85:115]
    assert overlap.min() < 140.0 and overlap.max() > 160.0


def test_multiband_blending_removes_the_hard_seam():
    warps, masks = _overlapping_pair()
    blended = blend_multiband(warps, masks, levels=4)[:, :, 0]

    row = blended[50]
    assert np.abs(np.diff(row)).max() < 60.0, "the overlap should ramp, not step"
    assert row[0] == pytest.approx(100.0, abs=5.0)
    assert row[-1] == pytest.approx(200.0, abs=5.0)


def test_blend_dispatches_and_validates_the_method():
    warps, masks = _overlapping_pair()
    assert blend(warps, masks, method="feather").shape == (100, 200, 3)
    assert blend(warps, masks, method="multiband").shape == (100, 200, 3)
    with pytest.raises(ValueError):
        blend(warps, masks, method="average")


def test_crop_to_content_trims_uncovered_borders():
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    image[10:40, 20:60] = 255
    coverage = np.zeros((60, 80), dtype=np.uint16)
    coverage[10:40, 20:60] = 1
    cropped, cropped_coverage, origin = crop_to_content(image, coverage)
    assert cropped.shape == (30, 40, 3)
    assert cropped_coverage.shape == (30, 40)
    assert origin == (20, 10)


def test_to_uint8_clips_out_of_range_values():
    result = to_uint8(np.array([[-5.0, 0.0, 127.6, 300.0]]))
    assert result.tolist() == [[0, 0, 127, 255]]
    assert result.dtype == np.uint8



def test_canvas_rejects_extreme_translation_before_allocation():
    from src.errors import StitchingError

    with pytest.raises(StitchingError, match="safety limit"):
        compute_canvas(
            [np.eye(3), translation_matrix(1_000_000, 0)],
            [(200, 100), (200, 100)],
        )


def test_canvas_rejects_non_finite_transform():
    from src.errors import StitchingError

    invalid = np.eye(3)
    invalid[0, 2] = np.inf
    with pytest.raises(StitchingError, match="invalid homography"):
        compute_canvas([invalid], [(100, 80)])


@pytest.mark.parametrize("size", [(0, 100), (100, 0), (-1, 20)])
def test_canvas_rejects_non_positive_image_dimensions(size):
    with pytest.raises(ValueError, match="positive"):
        compute_canvas([np.eye(3)], [size])


def test_canvas_rejects_homography_with_projective_pole_inside_image():
    from src.errors import StitchingError

    # The denominator is 1 - 0.02*x, which crosses zero inside a 100 px image.
    pole_crossing = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.02, 0.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(StitchingError, match="through infinity"):
        compute_canvas([pole_crossing], [(100, 80)])
