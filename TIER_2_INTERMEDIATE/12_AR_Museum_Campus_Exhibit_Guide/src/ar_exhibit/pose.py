"""Planar pose estimation for a detected marker."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraIntrinsics
from .markers import MarkerDetection, marker_object_points

# A second solution whose reprojection error is within this many pixels of the
# best one is treated as an ambiguity rather than a clear winner. Square
# planar targets are symmetric enough that near edge-on views genuinely
# support two poses, and the flag is a warning rather than a rejection.
AMBIGUITY_TOLERANCE_PX = 1.0


class PoseEstimationError(RuntimeError):
    """Raised when a marker's pose cannot be estimated from its corners."""


@dataclass(frozen=True)
class MarkerPose:
    """Pose of one marker in camera coordinates.

    ``rvec`` and ``tvec`` follow the OpenCV convention: they map marker
    coordinates into camera coordinates, with the camera looking down its
    positive z axis. ``reprojection_error_px`` is the mean distance in pixels
    between the detected corners and the corners reprojected from this pose.
    """

    marker_id: int
    rvec: np.ndarray
    tvec: np.ndarray
    reprojection_error_px: float
    num_solutions: int = 1
    runner_up_reprojection_error_px: float = float("nan")

    @property
    def rotation_matrix(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64).reshape(3, 1))[0]

    @property
    def translation(self) -> np.ndarray:
        return np.asarray(self.tvec, dtype=np.float64).reshape(3)

    @property
    def distance_m(self) -> float:
        """Distance from the camera centre to the marker centre."""
        return float(np.linalg.norm(self.translation))

    @property
    def ambiguous(self) -> bool:
        """Whether a second pose fits the corners almost as well."""
        if self.num_solutions < 2 or not np.isfinite(self.runner_up_reprojection_error_px):
            return False
        return (
            self.runner_up_reprojection_error_px - self.reprojection_error_px
            < AMBIGUITY_TOLERANCE_PX
        )

    def as_dict(self) -> dict:
        return {
            "marker_id": int(self.marker_id),
            "rvec": np.asarray(self.rvec, dtype=np.float64).reshape(3).tolist(),
            "tvec": np.asarray(self.tvec, dtype=np.float64).reshape(3).tolist(),
            "distance_m": self.distance_m,
            "reprojection_error_px": float(self.reprojection_error_px),
            "ambiguous": bool(self.ambiguous),
        }


def reprojection_error_px(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> float:
    """Mean Euclidean distance between observed and reprojected corners."""
    projected = intrinsics.project(object_points, rvec, tvec)
    observed = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if projected.shape != observed.shape:
        raise ValueError(
            f"point count mismatch: {projected.shape[0]} projected vs {observed.shape[0]} observed"
        )
    return float(np.linalg.norm(projected - observed, axis=1).mean())


def estimate_marker_pose(
    corners: np.ndarray,
    intrinsics: CameraIntrinsics,
    marker_length: float,
    marker_id: int = 0,
    *,
    refine: bool = True,
) -> MarkerPose:
    """Estimate the pose of one square marker from its four image corners.

    Uses ``SOLVEPNP_IPPE_SQUARE``, which is the closed-form solution for a
    square planar target, then optionally refines with Levenberg-Marquardt on
    the full reprojection error. Distortion from ``intrinsics`` is applied
    during refinement and when scoring the solutions.
    """
    observed = np.asarray(corners, dtype=np.float64).reshape(4, 1, 2)
    if not np.all(np.isfinite(observed)):
        raise PoseEstimationError("marker corners contain non-finite values")

    edge_lengths = np.linalg.norm(np.roll(observed.reshape(4, 2), -1, axis=0) - observed.reshape(4, 2), axis=1)
    if float(edge_lengths.max()) < 2.0:
        raise PoseEstimationError("marker corners are degenerate (smaller than 2 px)")

    object_points = marker_object_points(marker_length)
    camera_matrix = np.asarray(intrinsics.camera_matrix, dtype=np.float64)
    dist_coeffs = np.asarray(intrinsics.dist_coeffs, dtype=np.float64).reshape(-1)

    count, rvecs, tvecs, errors = cv2.solvePnPGeneric(
        object_points,
        observed,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if count < 1 or rvecs is None:
        raise PoseEstimationError("solvePnP found no pose for these corners")

    scored = []
    for index in range(count):
        rvec = np.asarray(rvecs[index], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvecs[index], dtype=np.float64).reshape(3, 1)
        error = reprojection_error_px(object_points, observed, rvec, tvec, intrinsics)
        scored.append((error, rvec, tvec))
    scored.sort(key=lambda item: item[0])

    best_error, rvec, tvec = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else float("nan")

    if refine:
        rvec, tvec = cv2.solvePnPRefineLM(
            object_points, observed, camera_matrix, dist_coeffs, rvec.copy(), tvec.copy()
        )
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        best_error = reprojection_error_px(object_points, observed, rvec, tvec, intrinsics)

    if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        raise PoseEstimationError("pose refinement produced non-finite values")
    if float(tvec.reshape(3)[2]) <= 0.0:
        raise PoseEstimationError("marker is behind the camera")

    return MarkerPose(
        marker_id=int(marker_id),
        rvec=rvec,
        tvec=tvec,
        reprojection_error_px=float(best_error),
        num_solutions=int(count),
        runner_up_reprojection_error_px=float(runner_up),
    )


def estimate_poses(
    detections: list[MarkerDetection],
    intrinsics: CameraIntrinsics,
    marker_length: float,
    *,
    refine: bool = True,
) -> list[MarkerPose]:
    """Estimate poses for every detection, skipping ones that fail."""
    poses = []
    for detection in detections:
        try:
            poses.append(
                estimate_marker_pose(
                    detection.corners, intrinsics, marker_length, detection.marker_id, refine=refine
                )
            )
        except PoseEstimationError:
            continue
    return poses


def rotation_error_degrees(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices, in degrees."""
    estimated = np.asarray(estimated, dtype=np.float64).reshape(3, 3)
    reference = np.asarray(reference, dtype=np.float64).reshape(3, 3)
    delta = estimated @ reference.T
    cosine = (np.trace(delta) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def translation_error_m(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Euclidean distance between two camera-space translations, in metres."""
    return float(
        np.linalg.norm(
            np.asarray(estimated, dtype=np.float64).reshape(3)
            - np.asarray(reference, dtype=np.float64).reshape(3)
        )
    )
