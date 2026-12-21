"""Tests for planar pose estimation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_exhibit.calibration import CameraIntrinsics
from ar_exhibit.markers import MarkerDetector, marker_object_points
from ar_exhibit.pose import (
    MarkerPose,
    PoseEstimationError,
    estimate_marker_pose,
    estimate_poses,
    reprojection_error_px,
    rotation_error_degrees,
    translation_error_m,
)
from ar_exhibit.synthetic import SyntheticCamera, pose_facing_camera, project_points

from .conftest import MARKER_LENGTH, render_single_marker


def _pose_from(rvec: np.ndarray, tvec: np.ndarray, marker_id: int = 0) -> MarkerPose:
    return MarkerPose(
        marker_id=marker_id,
        rvec=np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        tvec=np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        reprojection_error_px=0.0,
    )


def test_recovers_pose_from_exact_projections(intrinsics: CameraIntrinsics):
    rvec, tvec = pose_facing_camera(1.1, yaw_deg=28.0, pitch_deg=7.0, roll_deg=-4.0)
    corners = project_points(
        marker_object_points(MARKER_LENGTH),
        rvec,
        tvec,
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
    )

    pose = estimate_marker_pose(corners, intrinsics, MARKER_LENGTH)

    assert rotation_error_degrees(pose.rotation_matrix, cv2.Rodrigues(rvec)[0]) < 1e-3
    assert translation_error_m(pose.translation, tvec) < 1e-6
    assert pose.reprojection_error_px < 1e-6
    assert pose.distance_m == pytest.approx(1.1, abs=1e-6)


def test_recovers_pose_from_a_rendered_marker(intrinsics: CameraIntrinsics, camera: SyntheticCamera):
    frame, rvec, tvec = render_single_marker(camera, marker_id=1, distance=0.8, yaw=25.0)
    detections = MarkerDetector().detect(frame)

    assert len(detections) == 1
    pose = estimate_marker_pose(
        detections[0].corners, intrinsics, MARKER_LENGTH, detections[0].marker_id
    )

    assert pose.marker_id == 1
    assert rotation_error_degrees(pose.rotation_matrix, cv2.Rodrigues(rvec)[0]) < 1.0
    assert translation_error_m(pose.translation, tvec) < 0.01
    assert pose.reprojection_error_px < 1.0
    assert pose.distance_m == pytest.approx(0.8, abs=0.01)


def test_degenerate_corners_raise(intrinsics: CameraIntrinsics):
    collapsed = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(PoseEstimationError, match="degenerate"):
        estimate_marker_pose(collapsed, intrinsics, MARKER_LENGTH)


def test_non_finite_corners_raise(intrinsics: CameraIntrinsics):
    corners = np.array([[0.0, 0.0], [10.0, 0.0], [np.nan, 10.0], [0.0, 10.0]])
    with pytest.raises(PoseEstimationError, match="non-finite"):
        estimate_marker_pose(corners, intrinsics, MARKER_LENGTH)


def test_rotation_error_is_zero_for_identical_rotations():
    rotation = cv2.Rodrigues(np.array([0.2, -0.4, 0.1]))[0]
    assert rotation_error_degrees(rotation, rotation) == pytest.approx(0.0, abs=1e-9)


def test_rotation_error_matches_a_known_angle():
    turn = cv2.Rodrigues(np.array([0.0, 0.0, np.pi / 2]))[0]
    assert rotation_error_degrees(turn, np.eye(3)) == pytest.approx(90.0, abs=1e-6)


def test_rotation_error_is_symmetric():
    first = cv2.Rodrigues(np.array([0.1, 0.2, 0.3]))[0]
    second = cv2.Rodrigues(np.array([-0.4, 0.1, 0.0]))[0]
    assert rotation_error_degrees(first, second) == pytest.approx(
        rotation_error_degrees(second, first), abs=1e-9
    )


def test_translation_error_is_euclidean_distance():
    assert translation_error_m([0.0, 0.0, 1.0], [0.0, 0.0, 2.0]) == pytest.approx(1.0)
    assert translation_error_m([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_reprojection_error_is_zero_for_consistent_points(intrinsics: CameraIntrinsics):
    rvec, tvec = pose_facing_camera(1.0, yaw_deg=10.0)
    points = marker_object_points(MARKER_LENGTH)
    corners = project_points(points, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs)

    assert reprojection_error_px(points, corners, rvec, tvec, intrinsics) < 1e-6


def test_reprojection_error_rejects_mismatched_point_counts(intrinsics: CameraIntrinsics):
    rvec, tvec = pose_facing_camera(1.0)
    points = marker_object_points(MARKER_LENGTH)
    with pytest.raises(ValueError, match="point count mismatch"):
        reprojection_error_px(points, np.zeros((3, 2)), rvec, tvec, intrinsics)


def test_pose_reports_ambiguity_as_a_boolean(intrinsics: CameraIntrinsics):
    rvec, tvec = pose_facing_camera(1.0)
    corners = project_points(
        marker_object_points(MARKER_LENGTH),
        rvec,
        tvec,
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
    )
    pose = estimate_marker_pose(corners, intrinsics, MARKER_LENGTH)
    assert isinstance(pose.ambiguous, bool)


def test_estimate_poses_skips_failures(intrinsics: CameraIntrinsics):
    from ar_exhibit.markers import MarkerDetection

    good_rvec, good_tvec = pose_facing_camera(0.8)
    good = project_points(
        marker_object_points(MARKER_LENGTH),
        good_rvec,
        good_tvec,
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
    ).astype(np.float32)
    detections = [
        MarkerDetection(marker_id=0, corners=good),
        MarkerDetection(marker_id=1, corners=np.zeros((4, 2), dtype=np.float32)),
    ]

    poses = estimate_poses(detections, intrinsics, MARKER_LENGTH)

    assert [pose.marker_id for pose in poses] == [0]


def test_pose_serialisation_contains_the_reported_fields(intrinsics: CameraIntrinsics):
    rvec, tvec = pose_facing_camera(0.9)
    pose = _pose_from(rvec, tvec, marker_id=2)
    payload = pose.as_dict()

    assert payload["marker_id"] == 2
    assert len(payload["rvec"]) == 3
    assert payload["distance_m"] == pytest.approx(0.9)
    assert payload["ambiguous"] is False
