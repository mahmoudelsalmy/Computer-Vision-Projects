"""Command line interface tests: exit codes, outputs and argument handling."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from conftest import marker_image, tilted_scene
from src import cli


@pytest.fixture
def scene_path(tmp_path):
    image, _ = tilted_scene(tilt_deg=20.0, square_mm=55.0)
    path = tmp_path / "scene.png"
    cv2.imwrite(str(path), image)
    return path


def test_measures_a_scene_and_writes_outputs(scene_path, tmp_path):
    out = tmp_path / "out"
    code = cli.main([str(scene_path), "--out-dir", str(out), "--json"])
    assert code == cli.EXIT_OK
    payload = json.loads((out / "measurements.json").read_text())
    assert payload["item_count"] == 1
    assert payload["measurements"][0]["width_mm"] == pytest.approx(55.0, abs=2.0)
    assert (out / "annotated.png").exists()


def test_missing_file_returns_bad_input(tmp_path):
    code = cli.main([str(tmp_path / "does_not_exist.png"), "--out-dir", str(tmp_path / "out")])
    assert code == cli.EXIT_BAD_INPUT


def test_unreadable_file_returns_bad_input(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"this is not an image")
    code = cli.main([str(path), "--out-dir", str(tmp_path / "out")])
    assert code == cli.EXIT_BAD_INPUT


def test_missing_marker_returns_calibration_failure(tmp_path):
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), np.full((600, 800, 3), 190, np.uint8))
    code = cli.main([str(path), "--out-dir", str(tmp_path / "out")])
    assert code == cli.EXIT_CALIBRATION_FAILED


def test_no_produce_returns_no_produce_code(tmp_path):
    path = tmp_path / "marker_only.png"
    cv2.imwrite(str(path), marker_image())
    code = cli.main([str(path), "--out-dir", str(tmp_path / "out"), "--quiet"])
    assert code == cli.EXIT_NO_PRODUCE
    payload = json.loads((tmp_path / "out" / "measurements.json").read_text())
    assert payload["measurements"] == []


def test_manual_mode_requires_corners(scene_path, tmp_path):
    code = cli.main([str(scene_path), "--marker", "manual", "--out-dir", str(tmp_path / "out")])
    assert code == cli.EXIT_BAD_ARGUMENTS


def test_scalar_mode_requires_both_reference_values(scene_path, tmp_path):
    code = cli.main(
        [str(scene_path), "--marker", "scalar", "--reference-width-mm", "50",
         "--out-dir", str(tmp_path / "out")]
    )
    assert code == cli.EXIT_BAD_ARGUMENTS


def test_malformed_corner_string_is_rejected(scene_path, tmp_path):
    code = cli.main(
        [str(scene_path), "--marker", "manual", "--reference-corners", "1,2;3,4",
         "--out-dir", str(tmp_path / "out")]
    )
    assert code == cli.EXIT_BAD_ARGUMENTS


def test_unknown_colour_profile_is_rejected(scene_path, tmp_path):
    code = cli.main(
        [str(scene_path), "--colors", "chartreuse", "--out-dir", str(tmp_path / "out")]
    )
    assert code == cli.EXIT_BAD_ARGUMENTS


def test_scalar_mode_measures_a_scene(scene_path, tmp_path):
    image = cv2.imread(str(scene_path))
    code = cli.main(
        [str(scene_path), "--marker", "scalar", "--reference-width-mm", "50",
         "--reference-pixels", "150", "--out-dir", str(tmp_path / "out"), "--quiet"]
    )
    assert image is not None
    assert code in (cli.EXIT_OK, cli.EXIT_NO_PRODUCE)


def test_json_flag_prints_machine_readable_output(scene_path, tmp_path, capsys):
    code = cli.main([str(scene_path), "--out-dir", str(tmp_path / "out"), "--json"])
    captured = capsys.readouterr()
    assert code == cli.EXIT_OK
    payload = json.loads(captured.out)
    assert payload["calibration"]["marker_type"] == "aruco"


def test_table_output_mentions_the_item_count(scene_path, tmp_path, capsys):
    code = cli.main([str(scene_path), "--out-dir", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == cli.EXIT_OK
    assert "items=1" in captured.out
    assert "width_mm" in captured.out
