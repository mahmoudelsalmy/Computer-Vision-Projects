"""SIFT feature detection and reciprocal ratio-test descriptor matching."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.errors import StitchingError

DEFAULT_N_FEATURES = 4000
DEFAULT_RATIO = 0.72


@dataclass
class FeatureSet:
    """Keypoints and descriptors extracted from a single image."""

    points: np.ndarray
    descriptors: np.ndarray | None
    keypoints: tuple = ()

    def __len__(self) -> int:
        return int(self.points.shape[0])


@dataclass
class Correspondence:
    """Matched point pairs between a source and a target image."""

    source: np.ndarray
    target: np.ndarray
    distances: np.ndarray

    def __len__(self) -> int:
        return int(self.source.shape[0])


def empty_correspondence() -> Correspondence:
    """Return a correspondence set with no pairs."""
    zeros = np.empty((0, 2), dtype=np.float32)
    return Correspondence(source=zeros, target=zeros.copy(), distances=np.empty((0,), dtype=np.float32))


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an 8-bit BGR, BGRA or grayscale image to single-channel grayscale."""
    if image is None or not isinstance(image, np.ndarray):
        raise StitchingError("Expected an image array, got None or a non-array value")
    if image.dtype != np.uint8:
        raise StitchingError(f"Expected an 8-bit image, got dtype {image.dtype}")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise StitchingError(f"Unsupported image shape {image.shape}; expected HxW, HxWx3 or HxWx4")


def detect_features(image: np.ndarray, n_features: int = DEFAULT_N_FEATURES) -> FeatureSet:
    """Detect scale- and rotation-invariant SIFT keypoints and descriptors."""
    if n_features < 1:
        raise ValueError("n_features must be positive")
    gray = to_gray(image)
    sift = cv2.SIFT_create(
        nfeatures=int(n_features),
        nOctaveLayers=3,
        contrastThreshold=0.025,
        edgeThreshold=10,
        sigma=1.6,
    )
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) == 0:
        return FeatureSet(points=np.empty((0, 2), dtype=np.float32), descriptors=None, keypoints=())
    points = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    return FeatureSet(points=points, descriptors=descriptors.astype(np.float32, copy=False), keypoints=tuple(keypoints))


def _ratio_matches(candidates, ratio: float) -> dict[int, object]:
    """Return query-index -> best match for pairs that pass Lowe's ratio test."""
    accepted = {}
    for pair in candidates:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < ratio * second.distance:
            accepted[best.queryIdx] = best
    return accepted


def match_features(
    source: FeatureSet,
    target: FeatureSet,
    ratio: float = DEFAULT_RATIO,
    mutual: bool = True,
) -> Correspondence:
    """Match SIFT descriptors with Lowe's ratio test and reciprocal consistency.

    A match is retained only when it passes the ratio test in both directions
    and the reverse nearest neighbour points back to the original descriptor.
    This suppresses one-way descriptor collisions before geometric estimation.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be between 0 and 1 (exclusive)")
    if source.descriptors is None or target.descriptors is None:
        return empty_correspondence()
    if len(source) < 2 or len(target) < 2:
        return empty_correspondence()

    norm = cv2.NORM_L2 if source.descriptors.dtype.kind == "f" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    forward = _ratio_matches(
        matcher.knnMatch(source.descriptors, target.descriptors, k=2), ratio
    )
    if not forward:
        return empty_correspondence()

    if mutual:
        reverse = _ratio_matches(
            matcher.knnMatch(target.descriptors, source.descriptors, k=2), ratio
        )
        forward = {
            source_index: match
            for source_index, match in forward.items()
            if reverse.get(match.trainIdx) is not None
            and reverse[match.trainIdx].trainIdx == source_index
        }

    if not forward:
        return empty_correspondence()

    ordered = [forward[index] for index in sorted(forward)]
    source_indices = [match.queryIdx for match in ordered]
    target_indices = [match.trainIdx for match in ordered]
    return Correspondence(
        source=source.points[source_indices].astype(np.float32, copy=False),
        target=target.points[target_indices].astype(np.float32, copy=False),
        distances=np.asarray([match.distance for match in ordered], dtype=np.float32),
    )
