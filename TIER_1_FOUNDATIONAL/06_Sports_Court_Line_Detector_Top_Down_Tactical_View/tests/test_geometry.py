"""Tests for quadrilateral handling and homography estimation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import court
import geometry


def test_order_corners_returns_consistent_cycle_starting_top_left():
    points = [[480, 600], [100, 100], [80, 580], [500, 120]]
    ordered = geometry.order_corners(points)
    assert ordered.shape == (4, 2)
    assert np.allclose(ordered[0], [100, 100])
    assert np.allclose(ordered[2], [480, 600])


def test_order_corners_handles_a_strongly_rotated_quadrilateral():
    # A square rotated by 45 degrees: a sum/difference rule pairs the wrong
    # corners here, an angle sort does not.
    rotated = np.array([[100.0, 200.0], [200.0, 100.0], [300.0, 200.0], [200.0, 300.0]])
    ordered = geometry.order_corners(rotated)
    assert geometry.is_convex(ordered)
    assert geometry.polygon_area(ordered) == pytest.approx(20000.0, rel=1e-6)


def test_order_corners_rejects_duplicate_points():
    with pytest.raises(geometry.CourtGeometryError):
        geometry.order_corners([[0, 0], [0, 0], [10, 10], [10, 0]])


def test_order_corners_rejects_wrong_number_of_points():
    with pytest.raises(geometry.CourtGeometryError):
        geometry.order_corners([[0, 0], [10, 0], [10, 10]])


def test_order_corners_rejects_non_finite_coordinates():
    with pytest.raises(geometry.CourtGeometryError):
        geometry.order_corners([[0, 0], [10, 0], [np.nan, 10], [0, 10]])


def test_homography_recovers_known_correspondences():
    source = np.float32([[40, 30], [600, 55], [640, 420], [20, 400]])
    destination = court.canvas_corner_points()
    matrix = geometry.homography_from_quads(source, destination)
    assert geometry.mean_reprojection_error(matrix, source, destination) < 1e-6

    # And the inverse round-trips a point inside the court.
    point = np.array([[320.0, 220.0]])
    forward = geometry.apply_homography(matrix, point)
    back = geometry.apply_homography(np.linalg.inv(matrix), forward)
    assert np.allclose(back, point, atol=1e-6)


def test_homography_maps_corners_to_canvas_edges():
    source = np.float32([[10, 10], [900, 40], [940, 500], [5, 470]])
    matrix = geometry.court_homography(source, 40)
    width, height = court.canvas_size(40)
    projected = geometry.apply_homography(matrix, source)
    assert projected[0] == pytest.approx([0.0, 0.0], abs=1e-4)
    assert projected[2] == pytest.approx([23.77 * 40, 10.97 * 40], abs=1e-4)
    assert width == 951 and height == 439


def test_canvas_assignments_offers_two_axis_choices():
    quad = np.float32([[10, 10], [900, 40], [940, 500], [5, 470]])
    assignments = list(geometry.canvas_assignments(quad))
    assert len(assignments) == 2
    first, second = assignments[0][0], assignments[1][0]
    assert not np.allclose(first, second)


def test_validate_quad_rejects_degenerate_shapes():
    with pytest.raises(geometry.CourtGeometryError):
        geometry.validate_quad([[0, 0], [100, 0], [200, 0], [300, 0]], (720, 1280))
    with pytest.raises(geometry.CourtGeometryError):
        # Non-convex: the fourth point is inside the triangle of the others.
        geometry.validate_quad([[0, 0], [400, 0], [400, 400], [200, 100]], (720, 1280))
    with pytest.raises(geometry.CourtGeometryError):
        # Too small a share of the frame.
        geometry.validate_quad([[0, 0], [10, 0], [10, 10], [0, 10]], (720, 1280))


def test_quad_iou_is_one_for_identical_quads_and_zero_for_disjoint():
    quad = np.float32([[10, 10], [200, 10], [200, 200], [10, 200]])
    assert geometry.quad_iou(quad, quad) == pytest.approx(1.0)
    far = quad + 400
    assert geometry.quad_iou(quad, far, (800, 800)) == 0.0


def test_image_to_court_points_maps_corners_to_metres():
    source = np.float32([[10, 10], [900, 40], [940, 500], [5, 470]])
    matrix = geometry.court_homography(source, 40)
    metres = geometry.image_to_court_points(matrix, source, 40)
    assert metres[0] == pytest.approx([0.0, 0.0], abs=1e-4)
    assert metres[2] == pytest.approx([court.COURT_LENGTH_M, court.COURT_WIDTH_M], abs=1e-4)
