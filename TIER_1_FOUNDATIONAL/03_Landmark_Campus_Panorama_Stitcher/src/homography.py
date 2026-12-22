"""Robust homography estimation and composition of pairwise transforms."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.errors import StitchingError
from src.features import Correspondence

MIN_MATCHES = 8
DEFAULT_RANSAC_THRESHOLD = 2.0
MAX_SCALE = 5.0
MIN_SCALE = 1.0 / MAX_SCALE
MIN_INLIER_SPATIAL_COVERAGE = 0.015
MIN_INLIER_RATIO = 0.30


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


def _inlier_spatial_coverage(points: np.ndarray, inlier_mask: np.ndarray) -> float:
    """Measure how much of the matched-point footprint is supported by inliers.

    The convex-hull area of the inliers is divided by the bounding-box area of
    all matches. A small value means RANSAC found a locally consistent cluster
    while most of the matched image region remains unsupported.
    """
    all_points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    inlier_points = all_points[np.asarray(inlier_mask, dtype=bool)]
    if len(inlier_points) < 3:
        return 0.0
    span = np.ptp(all_points, axis=0)
    footprint_area = float(span[0] * span[1])
    if footprint_area <= 1e-9:
        return 0.0
    hull = cv2.convexHull(inlier_points.reshape(-1, 1, 2))
    return float(cv2.contourArea(hull)) / footprint_area


def estimate_homography(
    correspondence: Correspondence,
    ransac_threshold: float = DEFAULT_RANSAC_THRESHOLD,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    min_matches: int = MIN_MATCHES,
    min_inliers: int = MIN_MATCHES,
    refine: bool = True,
    min_spatial_coverage: float = MIN_INLIER_SPATIAL_COVERAGE,
    min_inlier_ratio: float = MIN_INLIER_RATIO,
) -> HomographyResult:
    """Estimate the source-to-target homography with RANSAC.

    After the robust fit the homography is re-solved by least squares on the
    inliers only, which removes the bias of a model that was fitted while
    outliers were still influencing it. Raises StitchingError when there are too
    few matches, when RANSAC finds no model, or when the model is degenerate.
    """
    if ransac_threshold <= 0:
        raise ValueError("ransac_threshold must be positive")
    if not 0.0 <= min_spatial_coverage < 1.0:
        raise ValueError("min_spatial_coverage must be in [0, 1)")
    if not 0.0 <= min_inlier_ratio <= 1.0:
        raise ValueError("min_inlier_ratio must be in [0, 1]")
    if len(correspondence) < min_matches:
        raise StitchingError(
            f"Only {len(correspondence)} matches survived the ratio test; "
            f"at least {min_matches} are needed. Capture more overlap between the views."
        )

    matrix, mask = cv2.findHomography(
        correspondence.source.astype(np.float64),
        correspondence.target.astype(np.float64),
        method=getattr(cv2, "USAC_MAGSAC", cv2.RANSAC),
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
    inlier_ratio = inliers / float(len(correspondence))
    if inlier_ratio < min_inlier_ratio:
        raise StitchingError(
            f"Homography inlier ratio {inlier_ratio:.3f} is below the required "
            f"{min_inlier_ratio:.3f}; refusing a weakly supported transform"
        )
    if not is_valid_homography(matrix):
        raise StitchingError("Estimated homography is degenerate or implausibly scaled")
    source_coverage = _inlier_spatial_coverage(correspondence.source, inlier_mask)
    target_coverage = _inlier_spatial_coverage(correspondence.target, inlier_mask)
    if min(source_coverage, target_coverage) < min_spatial_coverage:
        raise StitchingError(
            "Homography inliers cover too little of the matched image area "
            f"(source={source_coverage:.3f}, target={target_coverage:.3f}, "
            f"minimum={min_spatial_coverage:.3f}); refusing a locally supported transform"
        )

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
        inlier_ratio=inlier_ratio,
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
