"""Tests for the real-frame evaluation helpers, using no external images."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import court  # noqa: E402
import evaluate_real  # noqa: E402
import geometry  # noqa: E402
import metrics  # noqa: E402

#: A frontal 1280x720 view of the doubles court, in normalised coordinates.
FRONTAL = np.array([
    [0.25, 0.25, 2], [0.75, 0.25, 2], [0.25, 0.75, 2], [0.75, 0.75, 2],
    [0.28, 0.25, 2], [0.28, 0.75, 2], [0.72, 0.25, 2], [0.72, 0.75, 2],
    [0.30, 0.42, 2], [0.70, 0.42, 2], [0.30, 0.58, 2], [0.70, 0.58, 2],
    [0.50, 0.42, 2], [0.50, 0.58, 2],
], dtype=np.float64)


def test_read_label_round_trip(tmp_path):
    path = tmp_path / "frame.txt"
    values = " ".join(f"{v:.6f}" for v in FRONTAL.reshape(-1))
    path.write_text(f"0 0.5 0.5 0.5 0.5 {values}\n")
    label = evaluate_real.read_label(path)
    assert label.shape == (14, 3)
    np.testing.assert_allclose(label, FRONTAL, atol=1e-5)


def test_read_label_rejects_short_file(tmp_path):
    path = tmp_path / "short.txt"
    path.write_text("0 0.5 0.5 0.5 0.5 0.1 0.2 2\n")
    with pytest.raises(ValueError):
        evaluate_real.read_label(path)


def test_ground_truth_uses_the_four_doubles_corners():
    quad = evaluate_real.ground_truth(FRONTAL, (720, 1280))
    assert quad is not None
    assert quad.shape == (4, 2)
    np.testing.assert_allclose(quad[0], (320.0, 180.0), atol=1e-6)
    np.testing.assert_allclose(quad[2], (960.0, 540.0), atol=1e-6)


def test_ground_truth_rejects_hidden_corner():
    label = FRONTAL.copy()
    label[1, 2] = 0
    assert evaluate_real.ground_truth(label, (720, 1280)) is None


def test_ground_truth_rejects_degenerate_quad():
    label = FRONTAL.copy()
    label[0, :2] = label[1, :2]
    assert evaluate_real.ground_truth(label, (720, 1280)) is None


def test_annotation_mask_draws_nine_lines():
    mask = evaluate_real.annotation_line_mask(FRONTAL, (720, 1280))
    assert mask.shape == (720, 1280)
    assert mask.any()
    # Every annotated corner sits on paint, so the mask must cover each of them.
    for x, y, _ in FRONTAL[:4]:
        assert mask[int(round(y * 720)), int(round(x * 1280))] > 0


def test_projected_mask_matches_the_annotation_mask():
    truth = evaluate_real.ground_truth(FRONTAL, (720, 1280))
    homography = geometry.homography_from_quads(
        truth, court.canvas_corner_points(court.DEFAULT_PIXELS_PER_METRE))
    reference = evaluate_real.annotation_line_mask(FRONTAL, (720, 1280))
    predicted = evaluate_real.projected_line_mask(
        homography, (720, 1280), court.DEFAULT_PIXELS_PER_METRE)
    # A correct homography recovers most of the annotated paint.
    assert metrics.line_mask_f1(reference, predicted) > 0.5


def test_select_frames_is_deterministic_and_bounded(tmp_path):
    image_dir = tmp_path / "images" / "valid"
    image_dir.mkdir(parents=True)
    for clip in ("bbb", "aaa", "ccc"):
        for index in range(10):
            (image_dir / f"{clip}_{index * 50}.jpg").write_bytes(b"")
    first = evaluate_real.select_frames(image_dir, clips=2, per_clip=2)
    second = evaluate_real.select_frames(image_dir, clips=2, per_clip=2)
    assert [p.name for p in first] == [p.name for p in second]
    assert len(first) == 4
    assert {p.stem.rsplit("_", 1)[0] for p in first} == {"aaa", "bbb"}
