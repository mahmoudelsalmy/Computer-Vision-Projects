"""ArUco dictionary handling, marker detection and marker geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_DICTIONARY_NAME = "DICT_4X4_50"


@dataclass(frozen=True)
class MarkerDetection:
    """One detected marker: its dictionary id and its four image corners.

    Corners are ordered top-left, top-right, bottom-right, bottom-left in the
    marker's own frame, which is the order the ArUco detector returns and the
    order ``marker_object_points`` uses.
    """

    marker_id: int
    corners: np.ndarray  # shape (4, 2), float32

    def centroid(self) -> np.ndarray:
        """Image-space centre of the marker, as a (2,) array."""
        return np.asarray(self.corners, dtype=np.float64).reshape(4, 2).mean(axis=0)

    def side_length_px(self) -> float:
        """Mean edge length of the marker in pixels."""
        points = np.asarray(self.corners, dtype=np.float64).reshape(4, 2)
        edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        return float(edges.mean())


def get_dictionary(dictionary_name: str = DEFAULT_DICTIONARY_NAME) -> cv2.aruco.Dictionary:
    """Return a predefined ArUco dictionary by name, e.g. ``DICT_4X4_50``."""
    if not isinstance(dictionary_name, str) or not dictionary_name:
        raise ValueError("dictionary_name must be a non-empty string")
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"unknown ArUco dictionary: {dictionary_name!r}")
    dictionary_id = getattr(cv2.aruco, dictionary_name)
    if not isinstance(dictionary_id, int):
        raise ValueError(f"{dictionary_name!r} is not a predefined ArUco dictionary")
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def marker_object_points(marker_length: float) -> np.ndarray:
    """3D coordinates of the four marker corners, centred on the marker.

    The marker lies in the ``z = 0`` plane with ``x`` to the right and ``y``
    up, so the corners are ordered to match the detector's top-left,
    top-right, bottom-right, bottom-left image order. This is also the point
    order that ``cv2.SOLVEPNP_IPPE_SQUARE`` expects.

    ``marker_length`` is the side length of the printed marker in metres,
    measured between the outer edges of the black border.
    """
    if isinstance(marker_length, bool) or not isinstance(marker_length, (int, float)):
        raise ValueError("marker_length must be a number of metres")
    length = float(marker_length)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("marker_length must be a positive, finite length in metres")
    half = length / 2.0
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 view of ``image`` for detection."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array")
    if image.size == 0:
        raise ValueError("image is empty")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported image shape: {image.shape}")


class MarkerDetector:
    """Thin wrapper around the OpenCV ArUco detector with project defaults.

    The defaults lower ``minMarkerPerimeterRate`` so that distant markers are
    still considered, and enable sub-pixel corner refinement, which matters
    for pose accuracy: pose error grows roughly linearly with corner error.

    ``minMarkerDistanceRate`` is lowered from OpenCV's default of 0.125 to
    0.05. A marker that is printed large on a clean card produces several
    nested candidate quads at different threshold window sizes; at the default
    rate those candidates are close enough to be treated as one cluster and the
    cluster is discarded, so a large, well-printed marker is missed entirely.
    0.05 keeps one detection while still merging duplicates of the same marker.
    """

    def __init__(
        self,
        dictionary_name: str = DEFAULT_DICTIONARY_NAME,
        *,
        min_marker_perimeter_rate: float = 0.02,
        min_marker_distance_rate: float = 0.05,
        corner_refinement: bool = True,
        adaptive_threshold_window: int = 11,
    ) -> None:
        if min_marker_perimeter_rate <= 0.0:
            raise ValueError("min_marker_perimeter_rate must be positive")
        if not 0.0 <= min_marker_distance_rate < 1.0:
            raise ValueError("min_marker_distance_rate must be in [0, 1)")
        if adaptive_threshold_window < 3:
            raise ValueError("adaptive_threshold_window must be at least 3")

        self.dictionary_name = dictionary_name
        self.dictionary = get_dictionary(dictionary_name)

        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = adaptive_threshold_window
        params.adaptiveThreshWinSizeMax = max(adaptive_threshold_window * 3, 23)
        params.minMarkerPerimeterRate = float(min_marker_perimeter_rate)
        params.minMarkerDistanceRate = float(min_marker_distance_rate)
        params.cornerRefinementMethod = (
            cv2.aruco.CORNER_REFINE_SUBPIX if corner_refinement else cv2.aruco.CORNER_REFINE_NONE
        )
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
        self._detector = cv2.aruco.ArucoDetector(self.dictionary, params)

    def detect(self, image: np.ndarray) -> list[MarkerDetection]:
        """Detect every marker in ``image`` (BGR, BGRA or grayscale).

        Returns the detections sorted by marker id so that repeated runs on
        the same frame produce the same order.
        """
        gray = to_gray(image)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []

        detections = [
            MarkerDetection(marker_id=int(marker_id), corners=np.asarray(corner, dtype=np.float32).reshape(4, 2))
            for marker_id, corner in zip(ids.reshape(-1), corners)
        ]
        detections.sort(key=lambda detection: detection.marker_id)
        return detections
