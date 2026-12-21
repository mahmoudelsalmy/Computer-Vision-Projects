"""Canvas geometry, perspective warping and overlap blending."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.errors import StitchingError
from src.homography import translation_matrix

BLEND_METHODS = ("feather", "multiband")
DEFAULT_MULTIBAND_LEVELS = 4
FEATHER_EPSILON = 1e-6
MAX_CANVAS_PIXELS = 100_000_000
MAX_CANVAS_DIMENSION = 30_000


@dataclass(frozen=True)
class Canvas:
    """Output frame that contains every warped view.

    ``offset_x``/``offset_y`` are the coordinates of the canvas origin in the
    reference frame: a reference-frame point ``p`` lands at ``p - offset``.
    """

    width: int
    height: int
    offset_x: int
    offset_y: int


def compute_canvas(homographies: list[np.ndarray], sizes: list[tuple[int, int]]) -> Canvas:
    """Size a canvas that contains every image placed by its homography."""
    if len(homographies) != len(sizes):
        raise ValueError("homographies and sizes must have the same length")
    if not homographies:
        raise ValueError("At least one homography is required")

    corners = []
    for matrix, (width, height) in zip(homographies, sizes):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise StitchingError("Cannot size a canvas from an invalid homography")
        box = np.float64([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
        projected_h = box @ matrix.T
        denominators = projected_h[:, 2]
        # A zero crossing in the projective denominator means the image plane
        # crosses the homography's line at infinity; its footprint is unbounded.
        if (
            np.any(np.abs(denominators) < 1e-9)
            or (np.any(denominators > 0) and np.any(denominators < 0))
        ):
            raise StitchingError("Homography projects an image through infinity; refusing an unbounded canvas")
        projected = projected_h[:, :2] / denominators[:, None]
        corners.append(projected)
    stacked = np.vstack(corners)
    if not np.all(np.isfinite(stacked)):
        raise StitchingError("Projected image corners are not finite")

    min_x, min_y = np.floor(stacked.min(axis=0))
    max_x, max_y = np.ceil(stacked.max(axis=0))
    width = int(round(max_x - min_x))
    height = int(round(max_y - min_y))
    if width <= 0 or height <= 0:
        raise StitchingError(f"Degenerate panorama canvas of {width}x{height} pixels")
    if width > MAX_CANVAS_DIMENSION or height > MAX_CANVAS_DIMENSION or width * height > MAX_CANVAS_PIXELS:
        raise StitchingError(
            f"Panorama canvas {width}x{height} exceeds the safety limit "
            f"({MAX_CANVAS_PIXELS:,} pixels, {MAX_CANVAS_DIMENSION:,} px per side); "
            "check the estimated transforms and input overlap"
        )
    return Canvas(width=width, height=height, offset_x=int(min_x), offset_y=int(min_y))


def canvas_homography(matrix: np.ndarray, canvas: Canvas) -> np.ndarray:
    """Map a reference-frame homography into canvas coordinates."""
    return translation_matrix(-canvas.offset_x, -canvas.offset_y) @ np.asarray(matrix, np.float64)


def warp_image(image: np.ndarray, matrix: np.ndarray, canvas: Canvas) -> tuple[np.ndarray, np.ndarray]:
    """Warp an image into the canvas and return it with its coverage mask."""
    transform = canvas_homography(matrix, canvas)
    size = (canvas.width, canvas.height)
    warped = cv2.warpPerspective(
        image,
        transform,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ones = np.ones(image.shape[:2], dtype=np.uint8) * 255
    coverage = cv2.warpPerspective(
        ones,
        transform,
        size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask = (coverage > 0).astype(np.float32)
    return warped.astype(np.float32), mask


def _feather_weights(mask: np.ndarray) -> np.ndarray:
    """Weight every covered pixel by its distance to the edge of its own footprint.

    Pixels deep inside a view keep most of the weight, so the transition across
    an overlap follows the two distance ramps instead of a hard border.
    """
    binary = (mask > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return (distance + FEATHER_EPSILON) * (binary > 0)


def blend_feather(warps: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    """Weighted average of the warped views using distance-based feather weights."""
    accumulator = np.zeros_like(warps[0], dtype=np.float32)
    weight_sum = np.zeros(warps[0].shape[:2], dtype=np.float32)
    for warped, mask in zip(warps, masks):
        weight = _feather_weights(mask)
        accumulator += warped * weight[:, :, None]
        weight_sum += weight
    return accumulator / np.maximum(weight_sum, FEATHER_EPSILON)[:, :, None]


def _gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [image]
    for _ in range(levels - 1):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def _laplacian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    gaussian = _gaussian_pyramid(image, levels)
    laplacian = []
    for level in range(levels - 1):
        coarser = gaussian[level + 1]
        upsampled = cv2.pyrUp(coarser, dstsize=(gaussian[level].shape[1], gaussian[level].shape[0]))
        laplacian.append(gaussian[level] - upsampled)
    laplacian.append(gaussian[-1])
    return laplacian


def blend_multiband(
    warps: list[np.ndarray],
    masks: list[np.ndarray],
    levels: int = DEFAULT_MULTIBAND_LEVELS,
) -> np.ndarray:
    """Blend the views band by band so each frequency range crosses over separately."""
    height, width = warps[0].shape[:2]
    max_levels = int(np.log2(max(1, min(height, width)))) - 2
    levels = int(max(1, min(levels, max_levels)))

    accumulated = [np.zeros_like(level, dtype=np.float32) for level in _laplacian_pyramid(warps[0], levels)]
    weight_sums = [np.zeros_like(level, dtype=np.float32) for level in _gaussian_pyramid(masks[0], levels)]

    for warped, mask in zip(warps, masks):
        laplacian = _laplacian_pyramid(warped, levels)
        weights = _gaussian_pyramid(mask.astype(np.float32), levels)
        for level in range(levels):
            weight = weights[level]
            accumulated[level] += laplacian[level] * weight[:, :, None]
            weight_sums[level] += weight

    blended_levels = []
    for level in range(levels):
        denominator = np.maximum(weight_sums[level], FEATHER_EPSILON)
        blended_levels.append(accumulated[level] / denominator[:, :, None])

    result = blended_levels[-1]
    for level in range(levels - 2, -1, -1):
        target = blended_levels[level]
        result = cv2.pyrUp(result, dstsize=(target.shape[1], target.shape[0])) + target
    return result


def blend(
    warps: list[np.ndarray],
    masks: list[np.ndarray],
    method: str = "feather",
    multiband_levels: int = DEFAULT_MULTIBAND_LEVELS,
) -> np.ndarray:
    """Blend warped views with the requested method."""
    if method not in BLEND_METHODS:
        raise ValueError(f"Unknown blend method {method!r}; choose one of {BLEND_METHODS}")
    if len(warps) != len(masks) or not warps:
        raise ValueError("warps and masks must be non-empty and of equal length")
    if method == "multiband":
        return blend_multiband(warps, masks, levels=multiband_levels)
    return blend_feather(warps, masks)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip a float image to the 8-bit range."""
    return np.clip(image, 0, 255).astype(np.uint8)


def crop_to_content(image: np.ndarray, coverage: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Trim fully uncovered borders and report the crop origin."""
    rows = np.where(coverage.any(axis=1))[0]
    columns = np.where(coverage.any(axis=0))[0]
    if rows.size == 0 or columns.size == 0:
        raise StitchingError("The panorama has no covered pixels")
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1
    return image[top:bottom, left:right], coverage[top:bottom, left:right], (left, top)
