"""End-to-end tests for the command line interface."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from ar_exhibit.cli import main
from ar_exhibit.synthetic import SyntheticCamera, pose_facing_camera, render_checkerboard_view

from .conftest import MARKER_LENGTH, render_single_marker

BOARD_COLS = 9
BOARD_ROWS = 6


@pytest.fixture
def calibration_file(tmp_path, camera: SyntheticCamera):
    path = tmp_path / "camera.json"
    camera.intrinsics().save(path)
    return path


@pytest.fixture
def marker_frame(tmp_path, camera: SyntheticCamera):
    frame, _, _ = render_single_marker(camera, marker_id=0, distance=0.7)
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), frame)
    return path


def test_detect_prints_the_marker_ids(marker_frame, capsys):
    exit_code = main(["detect", str(marker_frame), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert [item["marker_id"] for item in payload] == [0]
    assert payload[0]["side_length_px"] > 0


def test_pose_prints_a_pose(marker_frame, calibration_file, capsys):
    exit_code = main(
        [
            "pose",
            str(marker_frame),
            "--calibration",
            str(calibration_file),
            "--marker-length",
            str(MARKER_LENGTH),
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload[0]["marker_id"] == 0
    assert payload[0]["distance_m"] == pytest.approx(0.7, abs=0.05)


def test_overlay_writes_an_image(tmp_path, marker_frame, calibration_file, capsys):
    output = tmp_path / "out" / "overlay.png"

    exit_code = main(
        [
            "overlay",
            str(marker_frame),
            "--calibration",
            str(calibration_file),
            "--output",
            str(output),
            "--marker-length",
            str(MARKER_LENGTH),
        ]
    )

    assert exit_code == 0
    assert output.is_file()
    written = cv2.imread(str(output))
    original = cv2.imread(str(marker_frame))
    assert written.shape == original.shape
    assert not np.array_equal(written, original)
    assert "wrote" in capsys.readouterr().out


def test_overlay_without_markers_leaves_the_frame_unchanged(
    tmp_path, calibration_file, camera: SyntheticCamera, capsys
):
    blank = tmp_path / "blank.png"
    frame = np.full((camera.height, camera.width, 3), 90, dtype=np.uint8)
    cv2.imwrite(str(blank), frame)
    output = tmp_path / "out.png"

    exit_code = main(
        [
            "overlay",
            str(blank),
            "--calibration",
            str(calibration_file),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert np.array_equal(cv2.imread(str(output)), frame)
    capsys.readouterr()


def test_overlay_reports_a_missing_input(calibration_file, tmp_path, capsys):
    exit_code = main(
        ["overlay", str(tmp_path / "absent.png"), "--calibration", str(calibration_file)]
    )

    assert exit_code == 2
    assert "not found" in capsys.readouterr().err


def test_overlay_reports_an_unreadable_image(tmp_path, calibration_file, capsys):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")

    exit_code = main(["overlay", str(broken), "--calibration", str(calibration_file)])

    assert exit_code == 2
    assert "could not read" in capsys.readouterr().err


def test_overlay_reports_invalid_calibration(tmp_path, marker_frame, capsys):
    broken = tmp_path / "camera.json"
    broken.write_text('{"camera_matrix": [[1, 2], [3, 4]]}', encoding="utf-8")

    exit_code = main(["overlay", str(marker_frame), "--calibration", str(broken)])

    assert exit_code == 2
    assert "missing" in capsys.readouterr().err


def test_calibrate_command_writes_a_calibration(tmp_path, camera: SyntheticCamera, capsys):
    views = tmp_path / "views"
    views.mkdir()
    for index in range(10):
        rvec, tvec = pose_facing_camera(0.4 + 0.04 * index, yaw_deg=-20.0 + 4.0 * index)
        view = render_checkerboard_view(
            camera,
            rvec,
            tvec,
            board_cols=BOARD_COLS,
            board_rows=BOARD_ROWS,
            square_size=0.025,
            seed=index,
        )
        cv2.imwrite(str(views / f"view_{index:02d}.png"), view)

    output = tmp_path / "camera.json"
    exit_code = main(
        [
            "calibrate",
            str(views),
            "--output",
            str(output),
            "--cols",
            str(BOARD_COLS),
            "--rows",
            str(BOARD_ROWS),
            "--min-views",
            "8",
        ]
    )

    assert exit_code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["camera_matrix"][0][0] == pytest.approx(600.0, rel=0.1)
    assert payload["num_views"] >= 8
    assert "calibrated" in capsys.readouterr().out


def test_calibrate_reports_a_missing_view_directory(tmp_path, capsys):
    exit_code = main(["calibrate", str(tmp_path / "absent")])

    assert exit_code == 2
    assert "not found" in capsys.readouterr().err
