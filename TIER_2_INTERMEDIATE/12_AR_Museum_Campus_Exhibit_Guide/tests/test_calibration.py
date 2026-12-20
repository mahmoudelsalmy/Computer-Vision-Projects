"""Tests for camera calibration from chessboard views."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ar_exhibit.calibration import (
    CameraIntrinsics,
    board_object_points,
    calibrate_from_files,
    calibrate_from_views,
    find_board_corners,
    list_view_files,
)
from ar_exhibit.synthetic import SyntheticCamera, pose_facing_camera, render_checkerboard_view

BOARD_COLS = 9
BOARD_ROWS = 6
SQUARE_SIZE = 0.025


def _synthetic_views(count: int = 10, camera: SyntheticCamera | None = None) -> list[np.ndarray]:
    camera = camera or SyntheticCamera.default(640, 480, 620.0)
    generator = np.random.default_rng(7)
    views = []
    for index in range(count):
        distance = 0.35 + 0.05 * index
        rvec, tvec = pose_facing_camera(
            distance,
            yaw_deg=float(generator.uniform(-30.0, 30.0)),
            pitch_deg=float(generator.uniform(-20.0, 20.0)),
            roll_deg=float(generator.uniform(-10.0, 10.0)),
            center=(float(generator.uniform(-0.04, 0.04)), float(generator.uniform(-0.03, 0.03))),
        )
        views.append(
            render_checkerboard_view(
                camera,
                rvec,
                tvec,
                board_cols=BOARD_COLS,
                board_rows=BOARD_ROWS,
                square_size=SQUARE_SIZE,
                seed=index,
            )
        )
    return views


def test_board_object_points_layout():
    points = board_object_points(BOARD_COLS, BOARD_ROWS, SQUARE_SIZE)

    assert points.shape == (BOARD_COLS * BOARD_ROWS, 3)
    assert np.allclose(points[:, 2], 0.0)
    assert np.isclose(points[1][0] - points[0][0], SQUARE_SIZE)
    assert np.isclose(points[BOARD_COLS][1] - points[0][1], SQUARE_SIZE)


def test_board_object_points_reject_bad_parameters():
    with pytest.raises(ValueError, match="3x3"):
        board_object_points(2, 6, 0.025)
    with pytest.raises(ValueError, match="square_size"):
        board_object_points(9, 6, 0.0)


def test_calibration_recovers_a_known_camera():
    camera = SyntheticCamera.default(640, 480, 620.0)
    views = _synthetic_views(10, camera)

    intrinsics = calibrate_from_views(
        views, BOARD_COLS, BOARD_ROWS, SQUARE_SIZE, min_views=8
    )

    assert intrinsics.num_views >= 8
    assert intrinsics.image_size == (640, 480)
    assert intrinsics.rms_reprojection_error < 1.0
    assert intrinsics.camera_matrix[0, 0] == pytest.approx(620.0, rel=0.05)
    assert intrinsics.camera_matrix[1, 1] == pytest.approx(620.0, rel=0.05)
    assert intrinsics.camera_matrix[0, 2] == pytest.approx(320.0, abs=5.0)
    assert intrinsics.camera_matrix[1, 2] == pytest.approx(240.0, abs=5.0)


def test_board_is_found_in_a_rendered_view():
    camera = SyntheticCamera.default(640, 480, 620.0)
    rvec, tvec = pose_facing_camera(0.5, yaw_deg=15.0)
    view = render_checkerboard_view(
        camera, rvec, tvec, board_cols=BOARD_COLS, board_rows=BOARD_ROWS, square_size=SQUARE_SIZE
    )

    corners = find_board_corners(view, BOARD_COLS, BOARD_ROWS)

    assert corners is not None
    assert corners.shape == (BOARD_COLS * BOARD_ROWS, 1, 2)


def test_too_few_usable_views_raises():
    views = _synthetic_views(4)
    with pytest.raises(ValueError, match="at least"):
        calibrate_from_views(views, BOARD_COLS, BOARD_ROWS, SQUARE_SIZE, min_views=8)


def test_views_of_different_sizes_raise():
    camera = SyntheticCamera.default(640, 480, 620.0)
    small = _synthetic_views(2, camera)
    large = _synthetic_views(2, SyntheticCamera.default(800, 600, 700.0))
    with pytest.raises(ValueError, match="expected"):
        calibrate_from_views(small + large, BOARD_COLS, BOARD_ROWS, SQUARE_SIZE, min_views=1)


def test_empty_view_list_raises():
    with pytest.raises(ValueError, match="at least one"):
        calibrate_from_views([])


def test_round_trip_through_json(tmp_path):
    camera = SyntheticCamera.default(640, 480, 620.0)
    original = CameraIntrinsics(
        camera_matrix=camera.camera_matrix,
        dist_coeffs=np.zeros(5),
        image_size=(640, 480),
        rms_reprojection_error=0.25,
        num_views=12,
    )

    path = original.save(tmp_path / "nested" / "camera.json")
    restored = CameraIntrinsics.load(path)

    assert np.allclose(restored.camera_matrix, original.camera_matrix)
    assert np.allclose(restored.dist_coeffs, original.dist_coeffs)
    assert restored.image_size == original.image_size
    assert restored.rms_reprojection_error == pytest.approx(0.25)
    assert restored.num_views == 12
    assert restored.width == 640
    assert restored.focal_length_px == pytest.approx(620.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"camera_matrix": [[1, 0], [0, 1]], "dist_coeffs": [], "image_size": [10, 10]},
        {"camera_matrix": [[0, 0, 5], [0, 0, 5], [0, 0, 1]], "dist_coeffs": [], "image_size": [10, 10]},
        {"camera_matrix": [[1, 0, 5], [0, 1, 5], [0, 0, 1]], "dist_coeffs": [1, 2, 3], "image_size": [10, 10]},
        {"camera_matrix": [[1, 0, 5], [0, 1, 5], [0, 0, 1]], "dist_coeffs": [], "image_size": [0, 10]},
        {"camera_matrix": [[1, 0, 5], [0, 1, 5], [0, 0, 1]], "dist_coeffs": []},
        {"camera_matrix": [[1, 0, 5], [0, 1, 5], [0, 0, 1]], "dist_coeffs": [], "image_size": [10, 10],
         "rms_reprojection_error": -1.0},
    ],
)
def test_invalid_calibration_data_is_rejected(payload):
    with pytest.raises(ValueError):
        CameraIntrinsics.from_dict(payload)


def test_non_finite_matrix_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        CameraIntrinsics(
            camera_matrix=np.array([[np.nan, 0, 5], [0, 1, 5], [0, 0, 1]]),
            dist_coeffs=np.zeros(5),
            image_size=(10, 10),
        )


def test_missing_calibration_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        CameraIntrinsics.load(tmp_path / "absent.json")


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        CameraIntrinsics.load(path)


def test_save_writes_readable_json(tmp_path):
    path = CameraIntrinsics(
        camera_matrix=np.eye(3), dist_coeffs=np.zeros(5), image_size=(4, 4)
    ).save(tmp_path / "camera.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["image_size"] == [4, 4]
    assert payload["rms_reprojection_error"] is None


def test_list_view_files_rejects_missing_and_empty_directories(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_view_files(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="no calibration images"):
        list_view_files(tmp_path)


def test_calibrate_from_files_reads_views_from_disk(tmp_path):
    camera = SyntheticCamera.default(640, 480, 620.0)
    import cv2

    paths = []
    for index, view in enumerate(_synthetic_views(10, camera)):
        path = tmp_path / f"view_{index:02d}.png"
        cv2.imwrite(str(path), view)
        paths.append(path)

    intrinsics = calibrate_from_files(paths, BOARD_COLS, BOARD_ROWS, SQUARE_SIZE, min_views=8)

    assert intrinsics.camera_matrix[0, 0] == pytest.approx(620.0, rel=0.05)


def test_calibrate_from_files_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        calibrate_from_files([tmp_path / "absent.png"])
