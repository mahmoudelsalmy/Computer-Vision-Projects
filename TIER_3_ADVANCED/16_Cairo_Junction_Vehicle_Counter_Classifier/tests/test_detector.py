"""Foreground detection: contour filtering and invalid input."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_frame
from vehicle_counter.detector import DetectorConfig, ForegroundDetector


def test_invalid_frames_are_rejected():
    detector = ForegroundDetector()
    with pytest.raises(ValueError):
        detector.detect(None)
    with pytest.raises(ValueError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10, 4), dtype=np.uint8))


def test_grayscale_frames_are_accepted():
    detector = ForegroundDetector()
    detector.prime(np.full((240, 320), 120, dtype=np.uint8))
    detections = detector.detect(np.full((240, 320), 120, dtype=np.uint8))
    assert detections == []


def test_static_scene_produces_no_detections():
    detector = ForegroundDetector()
    frame = make_frame([(140, 190, 34, 24)])
    detector.prime(frame)
    for _ in range(5):
        assert detector.detect(frame) == []


def test_small_blob_is_filtered_out():
    detector = ForegroundDetector(DetectorConfig(min_area=60))
    background = make_frame()
    detector.prime(background)
    tiny = make_frame([(150, 150, 4, 4)])  # 16 px: below min_area
    assert detector.detect(tiny) == []


def test_vehicle_sized_blob_is_detected():
    detector = ForegroundDetector(DetectorConfig(min_area=60))
    background = make_frame()
    detector.prime(background)
    frame = make_frame([(140, 150, 34, 24)])
    detections = detector.detect(frame)
    assert len(detections) == 1
    x, y, w, h = detections[0].bbox
    assert abs(x - 140) <= 2 and abs(y - 150) <= 2
    assert abs(w - 34) <= 2 and abs(h - 24) <= 2


def test_oversized_blob_is_filtered_out():
    detector = ForegroundDetector(DetectorConfig(max_area=4000))
    background = make_frame()
    detector.prime(background)
    huge = make_frame([(20, 20, 200, 180)])  # 36000 px: above max_area
    assert detector.detect(huge) == []


def test_thin_blob_fails_the_aspect_filter():
    detector = ForegroundDetector(DetectorConfig(min_aspect=0.7, max_aspect=2.8))
    background = make_frame()
    detector.prime(background)
    streak = make_frame([(40, 100, 120, 4)])  # aspect 30
    assert detector.detect(streak) == []


def test_two_blobs_are_returned_largest_first():
    detector = ForegroundDetector(DetectorConfig(min_area=60))
    background = make_frame()
    detector.prime(background)
    frame = make_frame([(40, 100, 20, 16), (200, 150, 40, 30)])
    detections = detector.detect(frame)
    assert len(detections) == 2
    assert detections[0].area >= detections[1].area
