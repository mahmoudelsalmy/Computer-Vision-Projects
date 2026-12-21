"""Video-level pipeline behaviour: no faces, unreadable input, normal video."""

from __future__ import annotations

import numpy as np
import pytest

from src import face_detect, model as model_lib, predict

cv2 = pytest.importorskip("cv2")


class StubDetector:
    def __init__(self, boxes):
        self.boxes = list(boxes)

    def detect(self, frame):
        return list(self.boxes)


def write_video(path, frames, size=(128, 128)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    if not writer.isOpened():
        pytest.skip("no video writer available in this environment")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return str(path)


def noise_frames(count=5):
    rng = np.random.default_rng(0)
    return [(rng.random((128, 128, 3)) * 255).astype(np.uint8) for _ in range(count)]


def test_video_with_no_faces_is_reported_as_no_faces(tmp_path):
    path = write_video(tmp_path / "blank.avi", noise_frames())
    net = model_lib.SmallFaceNet(input_size=64)
    result = predict.predict_video(path, net, StubDetector([]), input_size=64)
    assert result["status"] == "no_faces"
    assert result["label"] is None
    assert result["frames_read"] == 5
    assert result["frames_with_faces"] == 0


def test_video_with_faces_produces_a_decision(tmp_path):
    path = write_video(tmp_path / "faces.avi", noise_frames(4))
    net = model_lib.SmallFaceNet(input_size=64)
    result = predict.predict_video(path, net, StubDetector([(32, 32, 64, 64)]), input_size=64)
    assert result["status"] == "ok"
    assert result["label"] in (0, 1)
    assert result["frames_with_faces"] == 4
    assert 0.0 <= float(result["score"]) <= 1.0


def test_unreadable_input_raises(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_text("this is not a video")
    net = model_lib.SmallFaceNet(input_size=64)
    with pytest.raises(face_detect.InputError):
        predict.predict_video(str(bad), net, StubDetector([]), input_size=64)


def test_missing_input_raises(tmp_path):
    net = model_lib.SmallFaceNet(input_size=64)
    with pytest.raises(face_detect.InputError):
        predict.predict_video(str(tmp_path / "absent.mp4"), net, StubDetector([]), input_size=64)


def test_predict_image_without_faces():
    net = model_lib.SmallFaceNet(input_size=64)
    result = predict.predict_image(np.zeros((64, 64, 3), dtype=np.uint8), net, StubDetector([]))
    assert result["status"] == "no_faces"
    assert result["label"] is None
