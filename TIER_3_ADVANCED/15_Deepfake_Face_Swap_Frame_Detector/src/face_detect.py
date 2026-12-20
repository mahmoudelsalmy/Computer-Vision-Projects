"""Face detection and face-crop extraction.

The detector is a frontal-face Haar cascade. It was chosen because it needs no
model download, runs on CPU in a few milliseconds per frame and keeps the
project reproducible on a single core. Its limits (profile faces, heavy
occlusion, very small faces) are documented in the README.
"""

from __future__ import annotations

import os
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # (x, y, width, height) in pixels


class InputError(RuntimeError):
    """Raised when an input video or image cannot be opened or decoded."""


class HaarFaceDetector:
    """Frontal-face detector wrapping an OpenCV Haar cascade.

    ``detect`` returns boxes sorted by area, largest first, so that callers can
    treat the first box as the dominant face in the frame.
    """

    def __init__(
        self,
        cascade_path: Optional[str] = None,
        scale_factor: float = 1.05,
        min_neighbors: int = 3,
        min_face_pixels: int = 40,
        equalize: bool = True,
    ) -> None:
        path = cascade_path or os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        if not os.path.exists(path):
            raise InputError(f"Haar cascade file not found: {path}")
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise InputError(f"Failed to load Haar cascade: {path}")
        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_face_pixels = int(min_face_pixels)
        self.equalize = bool(equalize)

    def detect(self, frame: np.ndarray) -> List[Box]:
        if frame is None or getattr(frame, "size", 0) == 0:
            raise InputError("Empty frame passed to the face detector")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.equalize:
            gray = cv2.equalizeHist(gray)
        found = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_pixels, self.min_face_pixels),
        )
        boxes = [tuple(int(v) for v in box) for box in found]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes


def crop_face(
    frame: np.ndarray, box: Box, size: int = 96, margin: float = 0.2
) -> np.ndarray:
    """Crop one face box with a relative margin and resize it to ``size`` square."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise InputError("Empty frame passed to crop_face")
    height, width = frame.shape[:2]
    x, y, bw, bh = box
    mx, my = int(round(bw * margin)), int(round(bh * margin))
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(width, x + bw + mx), min(height, y + bh + my)
    if x1 <= x0 or y1 <= y0:
        raise InputError(f"Degenerate face box {box} for a {width}x{height} frame")
    crop = frame[y0:y1, x0:x1]
    shrinking = crop.shape[0] > size or crop.shape[1] > size
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def extract_face_crops(
    frame: np.ndarray, detector: HaarFaceDetector, size: int = 96, margin: float = 0.2
) -> List[np.ndarray]:
    """Return one square crop per detected face, largest face first."""
    return [crop_face(frame, box, size=size, margin=margin) for box in detector.detect(frame)]


def open_video(path: str) -> "cv2.VideoCapture":
    if not os.path.exists(path):
        raise InputError(f"Input file does not exist: {path}")
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise InputError(f"Could not open video for reading: {path}")
    return capture


def iter_frames(
    path: str, stride: int = 1, max_frames: Optional[int] = None
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(frame_index, frame)`` for every ``stride``-th frame of a video."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    capture = open_video(path)
    index = 0
    emitted = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                yield index, frame
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            index += 1
    finally:
        capture.release()


def extract_faces_from_video(
    video_path: str,
    out_dir: str,
    detector: Optional[HaarFaceDetector] = None,
    size: int = 224,
    stride: int = 5,
    max_frames: Optional[int] = None,
) -> dict:
    """Write resized face crops from a video to ``out_dir`` and return counts."""
    detector = detector or HaarFaceDetector()
    os.makedirs(out_dir, exist_ok=True)
    frames_read = 0
    faces_written = 0
    for index, frame in iter_frames(video_path, stride=stride, max_frames=max_frames):
        frames_read += 1
        for slot, box in enumerate(detector.detect(frame)):
            crop = crop_face(frame, box, size=size)
            cv2.imwrite(os.path.join(out_dir, f"frame_{index:06d}_{slot}.jpg"), crop)
            faces_written += 1
    if frames_read == 0:
        raise InputError(f"No decodable frames in video: {video_path}")
    return {"frames_read": frames_read, "faces_written": faces_written}
