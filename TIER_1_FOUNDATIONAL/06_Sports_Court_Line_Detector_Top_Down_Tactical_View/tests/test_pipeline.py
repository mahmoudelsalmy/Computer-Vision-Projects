"""End-to-end tests: detection, rectification and the reported measurements."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import court
import detect
import geometry
import metrics
import render
import synth


def test_projected_points_land_on_the_court_in_metres():
    scene = synth.render_scene(808, difficulty="easy")
    detection = detect.detect_court(scene.image)
    assert detection is not None
    metres = geometry.image_to_court_points(detection.homography, detection.canvas_order, 40)
    assert metres[0] == pytest.approx([0.0, 0.0], abs=0.05)
    assert metres[2] == pytest.approx([court.COURT_LENGTH_M, court.COURT_WIDTH_M], abs=0.05)


def test_ssim_is_one_for_identical_images_and_low_for_unrelated_ones():
    scene = synth.render_scene(909, difficulty="easy")
    assert metrics.ssim(scene.image, scene.image) == pytest.approx(1.0, abs=1e-6)
    # Same pixel histogram, structure destroyed: SSIM must collapse.
    shuffled = np.random.default_rng(0).permutation(scene.image.reshape(-1, 3)).reshape(
        scene.image.shape)
    assert metrics.ssim(scene.image, shuffled) < 0.5


def test_line_mask_f1_is_one_for_identical_masks():
    mask = court.court_line_mask(40, margin_px=0)
    assert metrics.line_mask_f1(mask, mask) == pytest.approx(1.0)


def test_line_mask_f1_tolerates_a_one_pixel_shift():
    mask = court.court_line_mask(40, margin_px=0)
    shifted = np.roll(mask, 1, axis=1)
    assert metrics.line_mask_f1(mask, shifted, tolerance_px=2.0) > 0.9


def test_draw_detection_marks_the_corners():
    scene = synth.render_scene(111, difficulty="easy")
    detection = detect.detect_court(scene.image)
    overlay = render.draw_detection(scene.image, detection)
    assert overlay.shape == scene.image.shape
    assert not np.array_equal(overlay, scene.image)


def test_draw_detection_handles_a_missing_detection():
    scene = synth.render_scene(112, difficulty="easy")
    overlay = render.draw_detection(scene.image, None)
    assert overlay.shape == scene.image.shape


def test_benchmark_runs_end_to_end(tmp_path):
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "benchmark.py"),
         "--cases", "3", "--seed", "7", "--out", str(tmp_path),
         "--save-examples", "1", "--quiet"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert report["cases"] == 3
    assert report["seed"] == 7
    assert report["summary"]["cases"] == 3
    assert len(report["cases_detail"]) == 3
    assert (tmp_path / "benchmark.json").exists()
    for path in report["examples"]:
        assert Path(path).exists() or (PROJECT_ROOT / path).exists()
