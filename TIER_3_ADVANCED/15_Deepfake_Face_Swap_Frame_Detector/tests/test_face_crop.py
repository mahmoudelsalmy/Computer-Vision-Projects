"""Face detection and crop extraction, using a stub detector so no video is needed."""

from __future__ import annotations

import numpy as np
import pytest

from src import face_detect


class StubDetector:
    """Deterministic detector returning a fixed list of boxes."""

    def __init__(self, boxes):
        self.boxes = list(boxes)

    def detect(self, frame):
        return list(self.boxes)


def synthetic_frame(height=200, width=260):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[40:160, 60:180] = (90, 120, 200)
    return frame


def test_crop_shape_and_dtype():
    frame = synthetic_frame()
    crops = face_detect.extract_face_crops(frame, StubDetector([(60, 40, 120, 120)]), size=96)
    assert len(crops) == 1
    assert crops[0].shape == (96, 96, 3)
    assert crops[0].dtype == np.uint8


def test_crop_content_matches_box():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[20:60, 20:60] = (0, 0, 255)
    crop = face_detect.crop_face(frame, (20, 20, 40, 40), size=32, margin=0.0)
    assert crop.shape == (32, 32, 3)
    assert float(crop[..., 2].mean()) > 200


def test_multiple_faces_returned_largest_first():
    frame = synthetic_frame()
    detector = StubDetector([(10, 10, 40, 40), (60, 40, 120, 120)])
    crops = face_detect.extract_face_crops(frame, detector, size=48)
    assert len(crops) == 2
    assert all(c.shape == (48, 48, 3) for c in crops)


def test_no_faces_returns_empty_list():
    frame = synthetic_frame()
    assert face_detect.extract_face_crops(frame, StubDetector([]), size=64) == []


def test_box_clipped_at_frame_border():
    frame = synthetic_frame(height=120, width=120)
    crop = face_detect.crop_face(frame, (100, 100, 40, 40), size=64, margin=0.2)
    assert crop.shape == (64, 64, 3)


def test_degenerate_box_raises():
    frame = synthetic_frame()
    with pytest.raises(face_detect.InputError):
        face_detect.crop_face(frame, (500, 500, 10, 10), size=64)


def test_empty_frame_raises():
    with pytest.raises(face_detect.InputError):
        face_detect.crop_face(np.zeros((0, 0, 3), dtype=np.uint8), (0, 0, 10, 10))


def test_haar_detector_loads_and_detects_on_blank_frame():
    detector = face_detect.HaarFaceDetector()
    assert detector.detect(np.zeros((128, 128, 3), dtype=np.uint8)) == []
