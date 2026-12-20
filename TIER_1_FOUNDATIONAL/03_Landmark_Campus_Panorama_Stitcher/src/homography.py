"""Robust homography estimation and composition of pairwise transforms."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.errors import StitchingError
from src.features import Correspondence

MIN_MATCHES = 8
DEFAULT_RANSAC_THRESHOLD = 4.0
MAX_SCALE = 5.0
MIN_SCALE = 1.0 / MAX_SCALE


@dataclass
class HomographyResult:
    """An estimated transform from the source image into the target image."""

    matrix: np.ndarray  # (3, 3) float64
    inlier_mask: np.ndarray  # (M,) bool
    matches: int
    inliers: int
    inlier_ratio: float


def translation_matrix(dx: float, dy: float) -> np.ndarray:
    """Return a 3x3 matrix translating by (dx, dy)."""
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]])


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography to an (N, 2) array of points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


def homography_scale(matrix: np.ndarray) -> float:
    """Return the uniform scale implied by the linear part of a homography."""
    linear = np.asarray(matrix, dtype=np.float64)[:2, :2]
    determinant = abs(float(np.linalg.det(linear)))
    if determinant <= 0.0:
        return 0.0
    return float(np.sqrt(determinant))


def is_valid_homography(matrix: np.ndarray, min_scale: float = MIN_SCALE, max_scale: float = MAX_SCALE) -> bool:
    """Reject transforms that are not finite, are degenerate, or rescale absurdly."""
    if matrix is None:
        return False
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return False
    if abs(matrix[2, 2]) < 1e-12:
        return False
    normalized = matrix / matrix[2, 2]
    scale = homography_scale(normalized)
    return min_scale <= scale <= max_scale


def estimate_homography(
    correspondence: Correspondence,
    ransac_threshold: float = DEFAULT_RANSAC_THRESHOLD,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    min_matches: int = MIN_MATCHES,
    min_inliers: int = MIN_MATCHES,
    refine: bool = True,
) -> HomographyResult:
    """Estimate the source-to-target homography with RANSAC.

    After the robust fit the homography is re-solved by least squares on the
    inliers only, which removes the bias of a model that was fitted while
    outliers were still influencing it. Raises StitchingError when there are too
    few matches, when RANSAC finds no model, or when the model is degenerate.
    """
    if ransac_threshold <= 0:
        raise ValueError("ransac_threshold must be positive")
    if len(correspondence) < min_matches:
        raise StitchingError(
            f"Only {len(correspondence)} matches survived the ratio test; "
            f"at least {min_matches} are needed. Capture more overlap between the views."
        )

    matrix, mask = cv2.findHomography(
        correspondence.source.astype(np.float64),
        correspondence.target.astype(np.float64),
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_threshold),
        maxIters=int(max_iterations),
        confidence=float(confidence),
    )
    if matrix is None or mask is None:
        raise StitchingError("RANSAC could not estimate a homography from the matched points")

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    if inliers < min_inliers:
        raise StitchingError(
            f"Homography has only {inliers} inliers out of {len(correspondence)} matches "
            f"(at least {min_inliers} required); the views probably do not overlap enough"
        )
    if not is_valid_homography(matrix):
        raise StitchingError("Estimated homography is degenerate or implausibly scaled")

    if refine:
        refined, _ = cv2.findHomography(
            correspondence.source[inlier_mask].astype(np.float64),
            correspondence.target[inlier_mask].astype(np.float64),
            method=0,
        )
        if refined is not None and is_valid_homography(refined):
            matrix = refined

    normalized = np.asarray(matrix, dtype=np.float64) / matrix[2, 2]
    return HomographyResult(
        matrix=normalized,
        inlier_mask=inlier_mask,
        matches=len(correspondence),
        inliers=inliers,
        inlier_ratio=inliers / float(len(correspondence)),
    )


def chain_homographies(pairwise: list[np.ndarray]) -> list[np.ndarray]:
    """Compose consecutive transforms into transforms relative to the first image.

    ``pairwise[i]`` maps image ``i + 1`` into the frame of image ``i``. The
    returned list starts with the identity for image 0 and holds one matrix per
    input image, all relative to image 0.
    """
    if not pairwise:
        raise ValueError("chain_homographies requires at least one pairwise transform")
    transforms = [np.eye(3, dtype=np.float64)]
    for matrix in pairwise:
        if not is_valid_homography(matrix):
            raise StitchingError("Refusing to chain a degenerate homography")
        transforms.append(transforms[-1] @ np.asarray(matrix, dtype=np.float64))
    return transforms
