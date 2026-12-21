"""Tests for the synthetic renderer that the benchmark and tests rely on."""

from __future__ import annotations

import numpy as np
import pytest

from ar_exhibit.synthetic import (
    MarkerPlacement,
    SyntheticCamera,
    composite_plane,
    default_background,
    pose_facing_camera,
    project_points,
    render_checkerboard,
    render_marker_card,
    render_scene,
)


def test_render_is_deterministic_for_a_fixed_seed(camera: SyntheticCamera):
    placement = MarkerPlacement(1, *pose_facing_camera(0.8, yaw_deg=10.0))

    first = render_scene([placement], camera, seed=42)
    second = render_scene([placement], camera, seed=42)
    different = render_scene([placement], camera, seed=43)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, different)


def test_render_has_the_requested_size_and_type(camera: SyntheticCamera):
    placement = MarkerPlacement(0, *pose_facing_camera(0.9))
    frame = render_scene([placement], camera, seed=0)

    assert frame.shape == (camera.height, camera.width, 3)
    assert frame.dtype == np.uint8


def test_frontal_pose_places_the_marker_in_front_of_the_camera():
    rvec, tvec = pose_facing_camera(1.5)
    assert tvec.reshape(3)[2] == pytest.approx(1.5)

    corners = project_points(
        np.array([[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]]),
        rvec,
        tvec,
        np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
    )
    # top-left corner of the marker must land up and to the left of the centre
    assert corners[0][0] < 320.0
    assert corners[0][1] < 240.0


def test_pose_facing_camera_rejects_bad_distance():
    with pytest.raises(ValueError):
        pose_facing_camera(0.0)
    with pytest.raises(ValueError):
        pose_facing_camera(-1.0)


def test_marker_card_has_a_white_quiet_zone():
    card, quad = render_marker_card(0, 0.15, pixels_per_meter=1000.0)

    assert card[0, 0] == 255
    assert card[card.shape[0] // 2, card.shape[1] // 2] in (0, 255)
    assert quad.shape == (4, 3)
    assert np.allclose(quad[:, 2], 0.0)


def test_marker_card_rejects_an_id_outside_the_dictionary():
    with pytest.raises(ValueError, match="outside dictionary"):
        render_marker_card(1000, 0.15)


def test_checkerboard_texture_alternates():
    texture, quad = render_checkerboard(9, 6, 0.025, square_pixels=10)

    assert texture.shape == (70, 100)
    assert texture[0, 0] != texture[0, 10]
    assert quad.shape == (4, 3)


def test_composite_plane_skips_geometry_behind_the_camera():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    texture = np.full((20, 20), 255, dtype=np.uint8)
    quad = np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])
    camera_matrix = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])

    result = composite_plane(
        canvas.copy(), texture, quad, np.zeros(3), np.array([0.0, 0.0, -1.0]), camera_matrix
    )

    assert not result.any()


def test_default_background_has_the_requested_shape():
    background = default_background(64, 48)
    assert background.shape == (48, 64, 3)
    assert background.dtype == np.uint8


def test_scaled_camera_keeps_the_principal_point_ratio():
    camera = SyntheticCamera.default(640, 480, 600.0)
    scaled = camera.scaled(2)

    assert scaled.image_size == (1280, 960)
    assert scaled.camera_matrix[0, 0] == pytest.approx(1200.0)
    assert scaled.camera_matrix[0, 2] == pytest.approx(640.0)
