"""Geometry helpers: corner ordering, side lengths and output sizing."""

from __future__ import annotations

import numpy as np
import pytest

from tagrect.geometry import (
    ID_CARD_ASPECT,
    canonical_size,
    is_convex,
    order_quad,
    orient_landscape,
    polygon_area,
    quad_aspect,
    rectangularity,
    side_lengths,
)


def test_order_quad_puts_points_in_corner_order():
    shuffled = [[420.0, 260.0], [60.0, 40.0], [80.0, 300.0], [400.0, 30.0]]
    ordered = order_quad(shuffled)
    assert ordered.shape == (4, 2)
    assert np.allclose(ordered[0], [60.0, 40.0])  # top-left
    assert np.allclose(ordered[1], [400.0, 30.0])  # top-right
    assert np.allclose(ordered[2], [420.0, 260.0])  # bottom-right
    assert np.allclose(ordered[3], [80.0, 300.0])  # bottom-left


def test_order_quad_handles_large_rotation():
    # A card rotated 60 degrees still has to be labelled consistently.
    centre = np.array([200.0, 200.0])
    angle = np.radians(60.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rectangle = np.array([[-150.0, -90.0], [150.0, -90.0], [150.0, 90.0], [-150.0, 90.0]])
    rotated = rectangle @ rotation.T + centre
    ordered = order_quad(rotated)
    assert is_convex(ordered)
    # Consecutive corners must be adjacent on the rectangle, not diagonal.
    for index in range(4):
        gap = np.linalg.norm(ordered[index] - ordered[(index + 1) % 4])
        assert gap <= 2.0 * 150.0 + 1e-3


def test_order_quad_rejects_degenerate_input():
    with pytest.raises(ValueError):
        order_quad([[0, 0], [10, 10], [10, 10], [0, 10]])
    with pytest.raises(ValueError):
        order_quad([[0, 0], [10, 10], [20, 20]])


def test_orient_landscape_makes_the_long_side_horizontal():
    portrait = np.array([[10.0, 10.0], [60.0, 12.0], [58.0, 300.0], [8.0, 296.0]])
    landscape = orient_landscape(portrait)
    top, right, bottom, left = side_lengths(landscape)
    assert 0.5 * (top + bottom) > 0.5 * (left + right)
    assert quad_aspect(landscape) > 1.0


def test_side_lengths_and_area_of_a_unit_rectangle():
    quad = [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]]
    top, right, bottom, left = side_lengths(quad)
    assert top == pytest.approx(100.0)
    assert bottom == pytest.approx(100.0)
    assert right == pytest.approx(50.0)
    assert left == pytest.approx(50.0)
    assert polygon_area(quad) == pytest.approx(5000.0)
    assert rectangularity(quad) == pytest.approx(1.0)


def test_rectangularity_drops_for_a_skewed_quad():
    skewed = [[0.0, 0.0], [100.0, 0.0], [60.0, 50.0], [40.0, 50.0]]
    assert rectangularity(skewed) < 0.75


def test_is_convex_detects_concave_quads():
    assert is_convex([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert not is_convex([[0, 0], [10, 0], [5, 5], [0, 10]])


def test_canonical_size_uses_the_card_width_and_canonical_aspect():
    quad = [[0.0, 0.0], [400.0, 0.0], [400.0, 252.0], [0.0, 252.0]]
    width, height = canonical_size(quad, aspect=ID_CARD_ASPECT)
    assert width == pytest.approx(400, abs=1)
    assert height == pytest.approx(round(400 / ID_CARD_ASPECT), abs=1)
    assert width / height == pytest.approx(ID_CARD_ASPECT, rel=0.01)


def test_canonical_size_respects_explicit_width_and_bounds():
    quad = [[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]]
    width, height = canonical_size(quad, aspect=2.0, width=1000, max_width=500)
    assert width == 500
    assert height == 250


def test_canonical_size_rejects_bad_aspect():
    with pytest.raises(ValueError):
        canonical_size([[0, 0], [10, 0], [10, 10], [0, 10]], aspect=0.0)
