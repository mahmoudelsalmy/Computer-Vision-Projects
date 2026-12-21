"""Rectification output geometry."""

from __future__ import annotations

import numpy as np
import pytest

from tagrect.geometry import ID_CARD_ASPECT, order_quad
from tagrect.rectification import estimate_aspect, validate_quad, warp_to_canonical


def card_on_black(corners, size=(500, 700)):
    """White quadrilateral on a black canvas, with the given corners."""
    canvas = np.zeros((size[0], size[1], 3), np.uint8)
    polygon = np.round(np.asarray(corners)).astype(np.int32).reshape(-1, 1, 2)
    import cv2

    cv2.fillConvexPoly(canvas, polygon, (255, 255, 255))
    return canvas


def test_warp_maps_the_card_to_the_whole_canvas():
    corners = np.array([[80.0, 90.0], [520.0, 60.0], [560.0, 300.0], [70.0, 320.0]])
    image = card_on_black(corners)
    warped, size, transform = warp_to_canonical(image, corners)
    assert transform.shape == (3, 3)
    assert size == (warped.shape[1], warped.shape[0])
    # Every canvas corner must land on card pixels.
    height, width = warped.shape[:2]
    for y, x in ((1, 1), (1, width - 2), (height - 2, width - 2), (height - 2, 1)):
        assert warped[y, x].mean() > 200


def test_warp_output_has_the_canonical_aspect_ratio():
    corners = np.array([[40.0, 40.0], [440.0, 40.0], [440.0, 292.0], [40.0, 292.0]])
    image = card_on_black(corners)
    warped, size, _ = warp_to_canonical(image, corners, aspect=ID_CARD_ASPECT)
    assert size[0] / size[1] == pytest.approx(ID_CARD_ASPECT, rel=0.02)


def test_warp_is_independent_of_corner_order():
    corners = np.array([[80.0, 90.0], [520.0, 60.0], [560.0, 300.0], [70.0, 320.0]])
    image = card_on_black(corners)
    first, size_first, _ = warp_to_canonical(image, corners)
    shuffled = corners[[2, 0, 3, 1]]
    second, size_second, _ = warp_to_canonical(image, shuffled)
    assert size_first == size_second
    assert np.abs(first.astype(np.int16) - second.astype(np.int16)).mean() < 2.0


def test_warp_rotates_a_portrait_photo_into_landscape():
    portrait = np.array([[200.0, 40.0], [380.0, 40.0], [380.0, 340.0], [200.0, 340.0]])
    image = card_on_black(portrait)
    warped, size, _ = warp_to_canonical(image, portrait)
    assert size[0] > size[1]
    assert warped[:, :, 0].mean() > 200


def test_explicit_width_controls_output_resolution():
    corners = np.array([[40.0, 40.0], [440.0, 40.0], [440.0, 292.0], [40.0, 292.0]])
    image = card_on_black(corners)
    warped, size, _ = warp_to_canonical(image, corners, width=800)
    assert size[0] == 800
    assert warped.shape[1] == 800


def test_validate_quad_rejects_collinear_and_tiny_quads():
    with pytest.raises(ValueError):
        validate_quad([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    with pytest.raises(ValueError):
        validate_quad([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])


def test_warp_rejects_an_empty_image():
    with pytest.raises(ValueError):
        warp_to_canonical(np.zeros((0, 0, 3), np.uint8), [[0, 0], [10, 0], [10, 10], [0, 10]])


def test_estimate_aspect_follows_the_quad_and_is_clamped():
    wide = np.array([[0.0, 0.0], [300.0, 0.0], [300.0, 100.0], [0.0, 100.0]])
    assert estimate_aspect(wide) == pytest.approx(2.6, abs=0.05)
    square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    assert estimate_aspect(square) == pytest.approx(1.2, abs=0.05)
