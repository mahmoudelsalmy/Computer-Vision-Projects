"""The committed sample must run through the documented command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import calibration as calibration_module  # noqa: E402
from src import pipeline  # noqa: E402

SAMPLE = PROJECT_ROOT / "data" / "input" / "sample.jpg"
TRUTH = PROJECT_ROOT / "data" / "input" / "sample_truth.json"


def test_sample_and_truth_are_committed():
    assert SAMPLE.is_file(), "run scripts/make_sample.py"
    assert TRUTH.is_file(), "run scripts/make_sample.py"


def test_sample_measures_every_item_within_a_millimetre():
    import cv2

    payload = json.loads(TRUTH.read_text(encoding="utf-8"))
    image = cv2.imread(str(SAMPLE))
    assert image is not None
    reference_px = payload["reference_width_mm"] * payload["px_per_mm"]
    calibration = calibration_module.scalar_calibration(
        payload["reference_width_mm"], reference_px, image.shape
    )
    result = pipeline.analyze(image, calibration)
    assert len(result.measurements) == len(payload["items"])
    measured = sorted(max(item.width_mm, item.height_mm) for item in result.measurements)
    expected = sorted(item["diameter_mm"] for item in payload["items"])
    assert all(abs(m - e) < 1.0 for m, e in zip(measured, expected)), (measured, expected)
