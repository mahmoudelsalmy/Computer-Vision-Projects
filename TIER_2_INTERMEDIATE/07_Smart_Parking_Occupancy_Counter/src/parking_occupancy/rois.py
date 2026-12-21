"""Bay region-of-interest definitions.

A bay ROI is a closed polygon in image coordinates. Every later stage
(features, classification, temporal smoothing, reporting) is keyed by the bay
id, so the polygon list is the single source of truth for the geometry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

#: Polygons smaller than this are treated as unusable rather than silently
#: producing a near-zero-area feature vector.
MIN_BAY_AREA_PX = 64.0


class RoiError(ValueError):
    """Raised when a bay polygon cannot be used as an ROI."""


@dataclass(frozen=True)
class BayRoi:
    """A single parking bay, defined by a closed polygon in image coordinates."""

    bay_id: str
    polygon: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.bay_id, str) or not self.bay_id:
            raise RoiError("bay id must be a non-empty string")
        poly = np.asarray(self.polygon, dtype=np.float32)
        if poly.ndim != 2 or poly.shape[1] != 2:
            raise RoiError(
                f"bay {self.bay_id!r}: polygon must be an (N, 2) array of points, "
                f"got shape {tuple(poly.shape)}"
            )
        if len(poly) < 3:
            raise RoiError(
                f"bay {self.bay_id!r}: a polygon needs at least 3 points, got {len(poly)}"
            )
        if not np.isfinite(poly).all():
            raise RoiError(f"bay {self.bay_id!r}: polygon contains non-finite coordinates")
        area = abs(float(cv2.contourArea(poly)))
        if area < MIN_BAY_AREA_PX:
            raise RoiError(
                f"bay {self.bay_id!r}: polygon area {area:.1f} px is below the "
                f"{MIN_BAY_AREA_PX:.0f} px minimum"
            )
        object.__setattr__(self, "polygon", poly)

    @property
    def area(self) -> float:
        return abs(float(cv2.contourArea(self.polygon)))

    @property
    def centroid(self) -> tuple[float, float]:
        c = self.polygon.mean(axis=0)
        return float(c[0]), float(c[1])

    def integer_points(self) -> np.ndarray:
        """Polygon vertices as int32, the form OpenCV drawing and filling need."""
        return np.round(self.polygon).astype(np.int32)

    def mask(self, frame_shape: Sequence[int]) -> np.ndarray:
        """Boolean mask of the polygon over a frame of ``frame_shape``.

        Vertices that fall outside the frame are clipped by OpenCV; a polygon
        that lies entirely outside the frame is an error, because the bay
        cannot be observed at all.
        """
        if len(frame_shape) < 2:
            raise RoiError(f"bay {self.bay_id!r}: frame shape {frame_shape!r} is not 2-D")
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if height <= 0 or width <= 0:
            raise RoiError(f"bay {self.bay_id!r}: frame shape {frame_shape!r} is empty")
        canvas = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(canvas, [self.integer_points()], 255)
        mask = canvas > 0
        if not mask.any():
            raise RoiError(
                f"bay {self.bay_id!r}: polygon lies outside the {width}x{height} frame"
            )
        return mask

    def to_dict(self) -> dict:
        return {"bay_id": self.bay_id, "polygon": self.polygon.round(3).tolist()}


def rois_from_polygons(polygons: Iterable[Sequence[Sequence[float]]],
                       prefix: str = "bay") -> list[BayRoi]:
    """Build ROIs from bare point lists, numbering them ``prefix_1``, ``prefix_2``, ..."""
    return [
        BayRoi(bay_id=f"{prefix}_{index}", polygon=np.asarray(points, dtype=np.float32))
        for index, points in enumerate(polygons, start=1)
    ]


def load_rois(path: str | Path) -> list[BayRoi]:
    """Load bay ROIs from JSON.

    Two layouts are accepted: a list of ``{"bay_id": ..., "polygon": [[x, y], ...]}``
    objects, or the legacy list of bare polygon point lists.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RoiError(f"ROI file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RoiError(f"ROI file {path} is not valid JSON: {exc}") from exc

    if not isinstance(payload, list) or not payload:
        raise RoiError(f"ROI file {path} must contain a non-empty JSON list")

    rois: list[BayRoi] = []
    for index, entry in enumerate(payload, start=1):
        if isinstance(entry, dict):
            if "polygon" not in entry:
                raise RoiError(f"ROI entry {index} in {path} has no 'polygon' key")
            bay_id = str(entry.get("bay_id") or f"bay_{index}")
            rois.append(BayRoi(bay_id=bay_id, polygon=np.asarray(entry["polygon"], dtype=np.float32)))
        elif isinstance(entry, list):
            rois.append(BayRoi(bay_id=f"bay_{index}", polygon=np.asarray(entry, dtype=np.float32)))
        else:
            raise RoiError(f"ROI entry {index} in {path} is neither an object nor a point list")

    ids = [roi.bay_id for roi in rois]
    if len(set(ids)) != len(ids):
        raise RoiError(f"ROI file {path} contains duplicate bay ids")
    return rois


def save_rois(path: str | Path, rois: Iterable[BayRoi]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [roi.to_dict() for roi in rois]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
