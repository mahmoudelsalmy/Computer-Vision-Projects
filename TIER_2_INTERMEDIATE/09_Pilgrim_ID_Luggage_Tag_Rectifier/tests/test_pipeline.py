"""Pipeline behaviour, input validation and the CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tagrect.cli import main as cli_main
from tagrect.errors import InputError
from tagrect.geometry import ID_CARD_ASPECT
from tagrect.pipeline import (
    RectifyOptions,
    load_image,
    parse_corner_string,
    process_file,
    rectify,
)
from tagrect.synthetic import render_card, render_scene

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def scene_file(tmp_path):
    rng = np.random.default_rng(5)
    card, _, _ = render_card(rng, width=420, lines=["OMAR SALEH", "ID 314159"])
    image, quad, _ = render_scene(card, rng, scene_size=(560, 760), severity=0.35)
    path = tmp_path / "tag.jpg"
    assert cv2.imwrite(str(path), image)
    return {"path": path, "image": image, "quad": quad}


def test_load_image_reads_a_real_file(scene_file):
    image = load_image(scene_file["path"])
    assert image.shape == scene_file["image"].shape


def test_load_image_reports_a_missing_file(tmp_path):
    with pytest.raises(InputError):
        load_image(tmp_path / "does_not_exist.jpg")


def test_load_image_reports_an_unreadable_file(tmp_path):
    broken = tmp_path / "notes.jpg"
    broken.write_text("this is not an image\n", encoding="utf-8")
    with pytest.raises(InputError):
        load_image(broken)


def test_load_image_rejects_a_directory(tmp_path):
    with pytest.raises(InputError):
        load_image(tmp_path)


def test_rectify_returns_a_canonical_card(scene_file):
    result = rectify(scene_file["image"])
    assert result.enhanced.shape == result.rectified.shape
    width, height = result.size
    assert width / height == pytest.approx(ID_CARD_ASPECT, rel=0.02)
    assert result.method.startswith("detected:")
    assert result.ocr_text is None


def test_rectify_accepts_manual_corners(scene_file):
    options = RectifyOptions(manual_corners=scene_file["quad"])
    result = rectify(scene_file["image"], options)
    assert result.method == "manual"
    assert result.size[0] > 100


def test_rectify_supports_automatic_aspect(scene_file):
    result = rectify(scene_file["image"], RectifyOptions(auto_aspect=True))
    assert 1.1 <= result.aspect <= 2.8


def test_rectify_rejects_an_empty_image():
    with pytest.raises(InputError):
        rectify(np.zeros((0, 0, 3), np.uint8))


def test_rectify_reports_an_image_without_a_card():
    blank = np.full((300, 400, 3), 90, np.uint8)
    from tagrect.errors import DetectionError

    with pytest.raises(DetectionError):
        rectify(blank)


def test_process_file_writes_both_outputs(scene_file, tmp_path):
    enhanced_path = tmp_path / "out" / "enhanced.jpg"
    rectified_path = tmp_path / "out" / "rectified.jpg"
    result = process_file(
        scene_file["path"], enhanced_path, rectified_path=rectified_path
    )
    assert enhanced_path.exists() and rectified_path.exists()
    written = cv2.imread(str(enhanced_path))
    assert written.shape == result.enhanced.shape


def test_process_file_propagates_input_errors(tmp_path):
    with pytest.raises(InputError):
        process_file(tmp_path / "missing.jpg", tmp_path / "out.jpg")


def test_parse_corner_string_orders_points():
    quad = parse_corner_string("420,260; 60,40; 80,300; 400,30")
    assert quad.shape == (4, 2)
    assert np.allclose(quad[0], [60, 40])


def test_parse_corner_string_rejects_wrong_counts():
    with pytest.raises(ValueError):
        parse_corner_string("1,2;3,4")
    with pytest.raises(ValueError):
        parse_corner_string("1,2,3;4,5,6;7,8,9;10,11,12")


def test_cli_writes_an_image_and_reports_json(scene_file, tmp_path, capsys):
    output = tmp_path / "cli_out.jpg"
    code = cli_main([str(scene_file["path"]), "-o", str(output), "--json"])
    assert code == 0
    assert output.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"].startswith("detected:")
    assert payload["size"][0] > 100


def test_cli_returns_two_for_a_missing_input(tmp_path, capsys):
    code = cli_main([str(tmp_path / "nope.jpg"), "-o", str(tmp_path / "out.jpg")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_cli_runs_as_a_script(scene_file, tmp_path):
    output = tmp_path / "script_out.jpg"
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src" / "main.py"), str(scene_file["path"]),
         "-o", str(output), "--no-clahe"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert completed.returncode == 0, completed.stderr
    assert output.exists()
