"""Tests for the anchored overlay projection and rendering."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ar_exhibit.calibration import CameraIntrinsics
from ar_exhibit.markers import MarkerDetector
from ar_exhibit.overlay import (
    DEFAULT_CONTENT,
    ExhibitContent,
    build_panel_texture,
    load_content,
    panel_object_points,
    project_panel,
    render_overlay,
)
from ar_exhibit.pose import MarkerPose, estimate_poses
from ar_exhibit.synthetic import SyntheticCamera, pose_facing_camera

from .conftest import MARKER_LENGTH, render_single_marker


def _pose(distance: float, yaw: float = 0.0, roll: float = 0.0, marker_id: int = 0) -> MarkerPose:
    rvec, tvec = pose_facing_camera(distance, yaw_deg=yaw, roll_deg=roll)
    return MarkerPose(
        marker_id=marker_id,
        rvec=rvec,
        tvec=tvec,
        reprojection_error_px=0.0,
    )


def test_panel_sits_above_the_marker_in_the_image(intrinsics: CameraIntrinsics):
    quad = project_panel(_pose(1.0), intrinsics, MARKER_LENGTH)

    assert quad is not None
    panel_centre = quad.mean(axis=0)
    marker_centre = intrinsics.project(
        np.zeros((1, 3)), *_rvec_tvec(_pose(1.0))
    )[0]

    assert panel_centre[1] < marker_centre[1]


def _rvec_tvec(pose: MarkerPose) -> tuple[np.ndarray, np.ndarray]:
    return pose.rvec, pose.tvec


def test_panel_width_halves_when_distance_doubles(intrinsics: CameraIntrinsics):
    near = project_panel(_pose(1.0), intrinsics, MARKER_LENGTH)
    far = project_panel(_pose(2.0), intrinsics, MARKER_LENGTH)

    near_width = np.linalg.norm(near[1] - near[0])
    far_width = np.linalg.norm(far[1] - far[0])

    assert far_width / near_width == pytest.approx(0.5, rel=0.02)


def test_panel_rotates_with_the_marker(intrinsics: CameraIntrinsics):
    upright = project_panel(_pose(1.0), intrinsics, MARKER_LENGTH)
    turned = project_panel(_pose(1.0, yaw=40.0), intrinsics, MARKER_LENGTH)

    upright_width = np.linalg.norm(upright[1] - upright[0])
    turned_width = np.linalg.norm(turned[1] - turned[0])

    # A yaw of 40 degrees foreshortens the panel horizontally by cos(40).
    assert turned_width / upright_width == pytest.approx(np.cos(np.radians(40.0)), rel=0.05)


def test_panel_follows_an_in_plane_rotation(intrinsics: CameraIntrinsics):
    upright = project_panel(_pose(1.0), intrinsics, MARKER_LENGTH)
    rolled = project_panel(_pose(1.0, roll=90.0), intrinsics, MARKER_LENGTH)

    upright_axis = upright[1] - upright[0]
    rolled_axis = rolled[1] - rolled[0]

    upright_angle = np.degrees(np.arctan2(upright_axis[1], upright_axis[0]))
    rolled_angle = np.degrees(np.arctan2(rolled_axis[1], rolled_axis[0]))

    assert abs(abs(rolled_angle - upright_angle) - 90.0) < 2.0


def test_panel_is_dropped_when_it_would_be_too_small(intrinsics: CameraIntrinsics):
    assert project_panel(_pose(1.0), intrinsics, MARKER_LENGTH, min_side_px=10_000.0) is None


def test_panel_object_points_sit_in_the_marker_plane():
    points = panel_object_points(MARKER_LENGTH)

    assert points.shape == (4, 3)
    assert np.allclose(points[:, 2], 0.0)
    assert points[:, 1].min() > MARKER_LENGTH / 2.0
    assert np.isclose(points.mean(axis=0)[0], 0.0)


def test_overlay_changes_pixels_inside_the_panel_only(intrinsics: CameraIntrinsics, camera: SyntheticCamera):
    frame, _, _ = render_single_marker(camera, marker_id=0, distance=0.7)
    poses = [estimate_poses(MarkerDetector().detect(frame), intrinsics, MARKER_LENGTH)[0]]

    rendered = render_overlay(frame, poses, DEFAULT_CONTENT, intrinsics, MARKER_LENGTH)

    quad = project_panel(poses[0], intrinsics, MARKER_LENGTH)
    changed = np.any(rendered != frame, axis=2)
    assert changed.sum() > 100

    ys, xs = np.nonzero(changed)
    assert xs.min() >= quad[:, 0].min() - 2
    assert xs.max() <= quad[:, 0].max() + 2
    assert ys.min() >= quad[:, 1].min() - 2


def test_overlay_leaves_unknown_markers_untouched(intrinsics: CameraIntrinsics, camera: SyntheticCamera):
    frame, _, _ = render_single_marker(camera, marker_id=0, distance=0.7)
    poses = [estimate_poses(MarkerDetector().detect(frame), intrinsics, MARKER_LENGTH)[0]]

    rendered = render_overlay(frame, poses, {}, intrinsics, MARKER_LENGTH)

    assert np.array_equal(rendered, frame)


def test_overlay_rejects_an_empty_frame(intrinsics: CameraIntrinsics):
    with pytest.raises(ValueError, match="non-empty"):
        render_overlay(np.zeros((0, 0, 3), np.uint8), [], DEFAULT_CONTENT, intrinsics, MARKER_LENGTH)


def test_panel_texture_matches_the_quad_aspect_ratio():
    texture = build_panel_texture(DEFAULT_CONTENT[0])
    quad = panel_object_points(MARKER_LENGTH)

    texture_aspect = texture.shape[1] / texture.shape[0]
    quad_width = np.linalg.norm(quad[1] - quad[0])
    quad_height = np.linalg.norm(quad[3] - quad[0])

    assert texture_aspect == pytest.approx(quad_width / quad_height, rel=0.02)


def test_panel_texture_rejects_tiny_sizes():
    with pytest.raises(ValueError, match="at least"):
        build_panel_texture(DEFAULT_CONTENT[0], size=(10, 10))


def test_content_validation():
    with pytest.raises(ValueError, match="title"):
        ExhibitContent(marker_id=0, title="  ", body="text")
    with pytest.raises(ValueError, match="marker_id"):
        ExhibitContent(marker_id=-1, title="Title", body="text")
    with pytest.raises(ValueError, match="accent"):
        ExhibitContent(marker_id=0, title="Title", body="text", accent=(0, 0))


def test_load_content_from_json(tmp_path):
    path = tmp_path / "exhibits.json"
    path.write_text(
        json.dumps({"3": {"title": "Archive", "body": "Lower floor.", "accent": [10, 20, 30]}}),
        encoding="utf-8",
    )

    content = load_content(path)

    assert list(content) == [3]
    assert content[3].title == "Archive"
    assert content[3].accent == (10, 20, 30)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps({"x": {"title": "Title"}}),
        json.dumps({"0": "Title"}),
        json.dumps({"0": {"body": "no title"}}),
    ],
)
def test_load_content_rejects_bad_files(tmp_path, payload):
    path = tmp_path / "exhibits.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_content(path)


def test_load_content_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_content(tmp_path / "absent.json")
