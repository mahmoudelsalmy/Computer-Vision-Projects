"""Tests for the capture evaluation used to close the real-data gap.

The photographs are rendered scenes from ``scripts/synthetic_scene.py``, so the
script's plumbing (CSV parsing, calibration, item selection, aggregation) is
tested end to end without any real capture.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_capture  # noqa: E402
from synthetic_scene import render_scene  # noqa: E402

HEADER = ["image", "item", "length_mm", "width_mm"]


def write_csv(path: Path, rows: list[list[object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def test_parse_measurements_reads_rows(tmp_path):
    path = write_csv(tmp_path / "measurements.csv",
                     [["photos/a.jpg", "tomato 1", 68, 61.5]])
    rows = evaluate_capture.parse_measurements(path)
    assert rows == [{"image": "photos/a.jpg", "item": "tomato 1",
                     "length_mm": 68.0, "width_mm": 61.5}]


def test_parse_measurements_rejects_bad_rows(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_capture.parse_measurements(tmp_path / "missing.csv")
    with pytest.raises(ValueError):
        evaluate_capture.parse_measurements(write_csv(tmp_path / "empty.csv", []))
    with pytest.raises(ValueError):
        evaluate_capture.parse_measurements(write_csv(tmp_path / "text.csv",
                                                      [["a.jpg", "x", "wide", 10]]))
    with pytest.raises(ValueError):
        evaluate_capture.parse_measurements(write_csv(tmp_path / "negative.csv",
                                                      [["a.jpg", "x", -1, 10]]))
    with pytest.raises(ValueError):
        evaluate_capture.parse_measurements(write_csv(tmp_path / "swapped.csv",
                                                      [["a.jpg", "x", 40, 60]]))


def test_parse_measurements_reports_a_missing_column(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("image,item,length_mm\nphotos/a.jpg,tomato,68\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        evaluate_capture.parse_measurements(path)


def render_single_item_capture(tmp_path: Path, tilt_deg: float = 0.0) -> tuple[Path, dict]:
    """Render one scene, save it as a capture, and return its true size."""
    scene = render_scene(case_index=0, seed=7, tilt_deg=tilt_deg, n_items=1)
    photos = tmp_path / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(photos / "item_01.jpg"), scene.image)
    item = scene.items[0]
    truth = {"image": "photos/item_01.jpg", "item": "rendered item",
             "length_mm": round(item.major_mm, 2), "width_mm": round(item.minor_mm, 2)}
    return tmp_path, truth


def test_evaluate_row_measures_a_rendered_item(tmp_path):
    captures, truth = render_single_item_capture(tmp_path)
    record = evaluate_capture.evaluate_row(
        captures, truth, "aruco", 50.0, 0, "DICT_4X4_50")
    assert record["status"] == "ok"
    assert record["items_detected"] == 1
    assert abs(float(record["length_error_mm"])) < 4.0
    assert abs(float(record["width_error_mm"])) < 4.0


def test_evaluate_row_reports_a_missing_marker(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "blank.jpg"), np.full((480, 640, 3), 120, np.uint8))
    record = evaluate_capture.evaluate_row(
        tmp_path, {"image": "photos/blank.jpg", "item": "x", "length_mm": 50.0,
                   "width_mm": 40.0}, "aruco", 50.0, 0, "DICT_4X4_50")
    assert record["status"] == "no_marker"
    assert record["measured_length_mm"] is None


def test_evaluate_row_reports_an_unreadable_file(tmp_path):
    record = evaluate_capture.evaluate_row(
        tmp_path, {"image": "photos/missing.jpg", "item": "x", "length_mm": 50.0,
                   "width_mm": 40.0}, "aruco", 50.0, 0, "DICT_4X4_50")
    assert record["status"] == "unreadable"


def test_summarise_averages_absolute_errors_and_keeps_the_bias_sign():
    records = [
        {"status": "ok", "length_mm": 100.0, "width_mm": 80.0,
         "length_error_mm": 2.0, "width_error_mm": -1.0, "items_detected": 1},
        {"status": "ok", "length_mm": 50.0, "width_mm": 40.0,
         "length_error_mm": -4.0, "width_error_mm": 1.0, "items_detected": 2},
        {"status": "no_marker", "length_mm": 60.0, "width_mm": 50.0,
         "length_error_mm": None, "width_error_mm": None, "items_detected": 0},
    ]
    metrics = evaluate_capture.summarise(records)
    assert metrics["captures"] == 3
    assert metrics["scored"] == 2
    assert metrics["mae_mm"] == pytest.approx(2.0)
    assert metrics["bias_mm"] == pytest.approx(-0.5)
    assert metrics["length_mae_mm"] == pytest.approx(3.0)
    assert metrics["width_mae_mm"] == pytest.approx(1.0)
    assert metrics["status_counts"]["no_marker"] == 1
    assert metrics["photos_with_extra_items"] == 1


def test_summarise_handles_no_scored_captures():
    metrics = evaluate_capture.summarise([
        {"status": "no_marker", "length_mm": 1.0, "width_mm": 1.0,
         "length_error_mm": None, "width_error_mm": None, "items_detected": 0},
    ])
    assert metrics["scored"] == 0
    assert metrics["mae_mm"] is None
    assert metrics["mape"] is None
