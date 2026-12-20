"""Overlay drawing for annotated output frames and video."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .pipeline import FrameResult
from .rois import BayRoi

OCCUPIED_COLOUR = (0, 0, 235)
EMPTY_COLOUR = (60, 190, 60)
TEXT_COLOUR = (255, 255, 255)
HUD_BACKGROUND = (32, 32, 32)


def draw_overlay(frame: np.ndarray, result: FrameResult, rois: Sequence[BayRoi],
                 show_scores: bool = False, label_bays: bool = True) -> np.ndarray:
    """Return a copy of ``frame`` with bay outlines and a status panel."""
    canvas = frame.copy()
    by_id = {roi.bay_id: roi for roi in rois}
    for observation in result.observations:
        roi = by_id[observation.bay_id]
        colour = OCCUPIED_COLOUR if observation.smoothed_occupied else EMPTY_COLOUR
        thickness = 2 if observation.smoothed_occupied else 1
        cv2.polylines(canvas, [roi.integer_points()], True, colour, thickness)
        if label_bays:
            cx, cy = roi.centroid
            text = observation.bay_id.split("_")[-1]
            if show_scores:
                text = f"{text} {observation.score:.3f}"
            cv2.putText(canvas, text, (int(cx) - 8, int(cy) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, colour, 1, cv2.LINE_AA)
    _draw_panel(canvas, result)
    return canvas


def _draw_panel(canvas: np.ndarray, result: FrameResult) -> None:
    total = len(result.observations)
    lines = [
        f"frame {result.frame_index}",
        f"occupied {result.occupied_count}/{total}",
        f"rate {result.occupancy_rate * 100:.1f}%",
    ]
    if result.timestamp_s is not None:
        lines.append(f"t={result.timestamp_s:.0f}s")
    width = 168
    height = 16 * len(lines) + 12
    cv2.rectangle(canvas, (8, 8), (8 + width, 8 + height), HUD_BACKGROUND, -1)
    for row, line in enumerate(lines):
        cv2.putText(canvas, line, (16, 26 + 16 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, TEXT_COLOUR, 1, cv2.LINE_AA)
