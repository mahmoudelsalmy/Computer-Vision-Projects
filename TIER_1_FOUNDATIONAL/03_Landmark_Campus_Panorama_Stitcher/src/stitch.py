"""N-image stitching pipeline: features, pairwise homographies, chaining, blending."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.errors import StitchingError
from src.features import DEFAULT_N_FEATURES, DEFAULT_RATIO, Correspondence, detect_features, match_features
from src.homography import DEFAULT_RANSAC_THRESHOLD, chain_homographies, estimate_homography
from src.warp import (
    DEFAULT_MULTIBAND_LEVELS,
    Canvas,
    blend,
    compute_canvas,
    crop_to_content,
    to_uint8,
    warp_image,
)

MIN_IMAGE_SIZE = 32


@dataclass
class PairReport:
    """Diagnostics for one matched pair of consecutive images."""

    left: int
    right: int
    matches: int
    inliers: int
    inlier_ratio: float
    overlap_ncc: float
    projected_left_center_x: float
    projected_center_x: float
    projected_right_center_x: float


@dataclass
class StitchResult:
    """The composed panorama plus the geometry and diagnostics behind it."""

    panorama: np.ndarray  # (H, W, 3) uint8
    coverage: np.ndarray  # (H, W) uint16, number of views covering each pixel
    canvas: Canvas
    homographies: list  # each image -> reference frame (image 0), before cropping
    pairs: list = field(default_factory=list)
    blend: str = "feather"
    correspondences: list = field(default_factory=list)


def validate_image(image: np.ndarray, index: int = 0) -> np.ndarray:
    """Check that an input is a usable 8-bit image and return it as 3-channel BGR."""
    if image is None or not isinstance(image, np.ndarray):
        raise StitchingError(f"Image {index} is not an image array")
    if image.size == 0 or image.ndim not in (2, 3):
        raise StitchingError(f"Image {index} is empty or has an unsupported shape {image.shape}")
    height, width = image.shape[:2]
    if height < MIN_IMAGE_SIZE or width < MIN_IMAGE_SIZE:
        raise StitchingError(
            f"Image {index} is {width}x{height} pixels; each view must be at least "
            f"{MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE}"
        )
    if image.dtype != np.uint8:
        raise StitchingError(f"Image {index} has dtype {image.dtype}; expected 8-bit pixels")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.shape[2] != 3:
        raise StitchingError(f"Image {index} has {image.shape[2]} channels; expected 1, 3 or 4")
    return image


def load_image(path: str, max_dim: int | None = None) -> np.ndarray:
    """Read one image from disk, optionally downscaling its longest side."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise StitchingError(f"Cannot read image {path!s}: missing file or unsupported format")
    if max_dim is not None and max_dim > 0:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > max_dim:
            scale = max_dim / float(longest)
            image = cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
    return validate_image(image, index=0)


def load_images(paths: list[str], max_dim: int | None = None) -> list[np.ndarray]:
    """Read a list of image paths in order."""
    if not paths:
        raise StitchingError("No input images were given")
    images = []
    for path in paths:
        try:
            images.append(load_image(path, max_dim=max_dim))
        except StitchingError as error:
            raise StitchingError(str(error)) from error
    return images



def overlap_ncc(source: np.ndarray, target: np.ndarray, matrix: np.ndarray) -> float:
    """Measure brightness-invariant correlation in the geometrically overlapping region."""
    source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    height, width = target_gray.shape
    warped = cv2.warpPerspective(
        source_gray, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    source_mask = np.full(source_gray.shape, 255, dtype=np.uint8)
    mask = cv2.warpPerspective(
        source_mask, matrix, (width, height), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8))
    valid = mask > 0
    if int(valid.sum()) < 256:
        return -1.0
    first = target_gray[valid].astype(np.float64)
    second = warped[valid].astype(np.float64)
    first -= first.mean()
    second -= second.mean()
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(first, second) / denominator)


def _pairwise_homography(
    features: list,
    index: int,
    ratio: float,
    ransac_threshold: float,
    min_inliers: int,
    source_image: np.ndarray,
    target_image: np.ndarray,
) -> tuple[np.ndarray, PairReport, Correspondence]:
    """Estimate the transform that maps image ``index`` into image ``index - 1``."""
    correspondence = match_features(features[index], features[index - 1], ratio=ratio)
    estimated = estimate_homography(
        correspondence,
        ransac_threshold=ransac_threshold,
        min_inliers=min_inliers,
    )
    similarity = overlap_ncc(source_image, target_image, estimated.matrix)
    source_height, source_width = source_image.shape[:2]
    horizontal_centres = np.asarray(
        [[0.0, source_height / 2.0], [source_width / 2.0, source_height / 2.0],
         [source_width - 1.0, source_height / 2.0]], dtype=np.float32
    )
    projected_x = cv2.perspectiveTransform(
        horizontal_centres.reshape(-1, 1, 2), estimated.matrix
    ).reshape(-1, 2)[:, 0]
    report = PairReport(
        left=index - 1,
        right=index,
        matches=estimated.matches,
        inliers=estimated.inliers,
        inlier_ratio=estimated.inlier_ratio,
        overlap_ncc=similarity,
        projected_left_center_x=float(projected_x[0]),
        projected_center_x=float(projected_x[1]),
        projected_right_center_x=float(projected_x[2]),
    )
    return estimated.matrix, report, correspondence


def stitch_images(
    images: list[np.ndarray],
    blend_method: str = "feather",
    ratio: float = DEFAULT_RATIO,
    n_features: int = DEFAULT_N_FEATURES,
    ransac_threshold: float = DEFAULT_RANSAC_THRESHOLD,
    min_inliers: int = 8,
    multiband_levels: int = DEFAULT_MULTIBAND_LEVELS,
    crop: bool = True,
) -> StitchResult:
    """Stitch two or more overlapping views into one panorama.

    Images are matched in the order given. Each consecutive pair contributes a
    homography into the previous image's frame; the transforms are composed into
    the frame of the first image, warped onto one canvas, and blended.
    """
    if len(images) < 2:
        raise StitchingError(f"At least two images are required, got {len(images)}")
    views = [validate_image(image, index=index) for index, image in enumerate(images)]

    features = [detect_features(view, n_features=n_features) for view in views]
    for index, feature_set in enumerate(features):
        if len(feature_set) < 8:
            raise StitchingError(
                f"Image {index} yielded only {len(feature_set)} keypoints; it has too little texture to match"
            )

    pairwise = []
    reports = []
    correspondences = []
    for index in range(1, len(views)):
        matrix, report, correspondence = _pairwise_homography(
            features, index, ratio, ransac_threshold, min_inliers,
            views[index], views[index - 1],
        )
        pairwise.append(matrix)
        reports.append(report)
        correspondences.append(correspondence)

    homographies = chain_homographies(pairwise)
    sizes = [(view.shape[1], view.shape[0]) for view in views]
    canvas = compute_canvas(homographies, sizes)

    warps = []
    masks = []
    coverage = np.zeros((canvas.height, canvas.width), dtype=np.uint16)
    for view, matrix in zip(views, homographies):
        warped, mask = warp_image(view, matrix, canvas)
        warps.append(warped)
        masks.append(mask)
        coverage += (mask > 0).astype(np.uint16)

    composite = blend(warps, masks, method=blend_method, multiband_levels=multiband_levels)
    panorama = to_uint8(composite)

    if crop:
        panorama, coverage, (left, top) = crop_to_content(panorama, coverage)
        canvas = Canvas(
            width=panorama.shape[1],
            height=panorama.shape[0],
            offset_x=canvas.offset_x + left,
            offset_y=canvas.offset_y + top,
        )

    return StitchResult(
        panorama=panorama,
        coverage=coverage,
        canvas=canvas,
        homographies=homographies,
        pairs=reports,
        blend=blend_method,
        correspondences=correspondences,
    )


def stitch_files(
    paths: list[str],
    output_path: str,
    blend_method: str = "feather",
    ratio: float = DEFAULT_RATIO,
    n_features: int = DEFAULT_N_FEATURES,
    ransac_threshold: float = DEFAULT_RANSAC_THRESHOLD,
    multiband_levels: int = DEFAULT_MULTIBAND_LEVELS,
    crop: bool = True,
    max_dim: int | None = None,
) -> StitchResult:
    """Load images from disk, stitch them and write the panorama."""
    images = load_images(paths, max_dim=max_dim)
    result = stitch_images(
        images,
        blend_method=blend_method,
        ratio=ratio,
        n_features=n_features,
        ransac_threshold=ransac_threshold,
        multiband_levels=multiband_levels,
        crop=crop,
    )
    if not cv2.imwrite(str(output_path), result.panorama):
        raise StitchingError(f"Could not write the panorama to {output_path!s}")
    return result
