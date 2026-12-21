"""Inference: score face crops, frames and whole videos."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch

from . import face_detect, model as model_lib
from .aggregate import DEFAULT_THRESHOLD, aggregate_video


def _resize(crop: np.ndarray, input_size: int) -> np.ndarray:
    if crop.shape[0] == input_size and crop.shape[1] == input_size:
        return crop
    return cv2.resize(crop, (input_size, input_size), interpolation=cv2.INTER_AREA)


def score_crops(
    crops: Sequence[np.ndarray],
    net: torch.nn.Module,
    input_size: int,
    batch_size: int = 32,
) -> List[float]:
    """Return the probability of the manipulated class for each crop."""
    if not crops:
        return []
    net.eval()
    scores: List[float] = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            chunk = crops[start:start + batch_size]
            array = np.stack([_resize(c, input_size) for c in chunk]).astype(np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
            tensor = (tensor - 0.5) / 0.5
            scores.extend(torch.softmax(net(tensor), dim=1)[:, 1].tolist())
    return scores


def predict_image(
    image: np.ndarray,
    net: torch.nn.Module,
    detector: face_detect.HaarFaceDetector,
    input_size: int = 64,
    crop_size: int = 96,
    margin: float = 0.05,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, object]:
    """Score the largest face in a single image."""
    boxes = detector.detect(image)
    if not boxes:
        return {"status": "no_faces", "label": None, "score": None, "boxes": []}
    crops = [face_detect.crop_face(image, box, size=crop_size, margin=margin) for box in boxes]
    scores = score_crops(crops, net, input_size)
    top = float(scores[0])
    return {
        "status": "ok",
        "label": int(top >= threshold),
        "score": top,
        "boxes": boxes,
        "scores": scores,
    }


def predict_video(
    path: str,
    net: torch.nn.Module,
    detector: face_detect.HaarFaceDetector,
    input_size: int = 64,
    crop_size: int = 96,
    margin: float = 0.05,
    stride: int = 1,
    max_frames: Optional[int] = None,
    threshold: float = DEFAULT_THRESHOLD,
    method: str = "mean",
) -> Dict[str, object]:
    """Score every sampled frame of a video and aggregate to a video decision."""
    if not os.path.exists(path):
        raise face_detect.InputError(f"Input file does not exist: {path}")
    frame_scores: List[float] = []
    frames_with_faces = 0
    frames_read = 0
    for index, frame in face_detect.iter_frames(path, stride=stride, max_frames=max_frames):
        frames_read += 1
        boxes = detector.detect(frame)
        if not boxes:
            continue
        crop = face_detect.crop_face(frame, boxes[0], size=crop_size, margin=margin)
        frame_scores.append(score_crops([crop], net, input_size)[0])
        frames_with_faces += 1
    if frames_read == 0:
        raise face_detect.InputError(f"No decodable frames in video: {path}")
    decision = aggregate_video(frame_scores, threshold=threshold, method=method)
    decision.update(
        {
            "path": path,
            "frames_read": frames_read,
            "frames_with_faces": frames_with_faces,
            "frame_scores": frame_scores,
        }
    )
    return decision
