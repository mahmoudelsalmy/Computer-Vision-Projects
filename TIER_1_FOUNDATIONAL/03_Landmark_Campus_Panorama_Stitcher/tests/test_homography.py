"""Tests for RANSAC homography estimation and transform composition."""

import numpy as np
import pytest

from src.errors import StitchingError
from src.features import Correspondence, detect_features, match_features
from src.homography import (
    chain_homographies,
    estimate_homography,
    is_valid_homography,
    transform_points,
    translation_matrix,
)
from tests.synthetic import crop, rotation_matrix, textured_scene, warp


def _correspondence(points, offset=(0.0, 0.0)):
    points = np.asarray(points, dtype=np.float32)
    return Correspondence(
        source=points,
        target=points + np.asarray(offset, dtype=np.float32),
        distances=np.ones(len(points), dtype=np.float32),
    )


def test_recovers_known_rotation_and_translation():
    scene = textured_scene(1000, 800, seed=5)
    left = crop(scene, 120, 150, 420, 320)
    width, height = left.shape[1], left.shape[0]
    expected = translation_matrix(30.0, -20.0) @ rotation_matrix(4.0, (width / 2, height / 2))
    right = warp(left, expected, width, height)

    correspondence = match_features(detect_features(left), detect_features(right))
    estimated = estimate_homography(correspondence)

    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    error = np.linalg.norm(
        transform_points(estimated.matrix, corners) - transform_points(expected, corners), axis=1
    )
    assert error.mean() < 2.0, f"mean corner error {error.mean():.2f} px"
    assert estimated.inliers >= 40
    assert estimated.inlier_ratio > 0.4


def test_identity_correspondence_gives_identity_transform():
    points = np.float32(
        [[10, 10], [200, 20], [180, 240], [30, 210], [100, 130], [60, 60], [150, 90], [90, 200]]
    )
    estimated = estimate_homography(_correspondence(points))
    assert np.allclose(estimated.matrix, np.eye(3), atol=1e-6)
    assert estimated.inliers == len(points)


def test_too_few_matches_raise_a_clear_error():
    points = np.float32([[0, 0], [10, 0], [10, 10]])
    with pytest.raises(StitchingError, match="at least 8"):
        estimate_homography(_correspondence(points))


def test_inconsistent_points_raise_a_clear_error():
    rng = np.random.default_rng(11)
    points = rng.uniform(0, 300, size=(200, 2)).astype(np.float32)
    scrambled = Correspondence(
        source=points,
        target=rng.uniform(0, 300, size=(200, 2)).astype(np.float32),
        distances=np.ones(200, dtype=np.float32),
    )
    with pytest.raises(StitchingError):
        estimate_homography(scrambled)


def test_degenerate_homographies_are_rejected():
    assert not is_valid_homography(np.zeros((3, 3)))
    assert not is_valid_homography(np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]]))
    assert not is_valid_homography(np.diag([100.0, 100.0, 1.0]))
    assert is_valid_homography(np.eye(3))


def test_chain_composes_consecutive_transforms():
    chained = chain_homographies([translation_matrix(10, 0), translation_matrix(0, 5)])
    assert len(chained) == 3
    assert np.allclose(chained[0], np.eye(3))
    assert np.allclose(chained[2], translation_matrix(10, 5))


def test_chain_rejects_degenerate_input():
    with pytest.raises(StitchingError):
        chain_homographies([np.zeros((3, 3))])


def test_rejects_homography_with_low_inlier_ratio(monkeypatch):
    rng = np.random.default_rng(123)
    source = rng.uniform(0, 400, size=(20, 2)).astype(np.float32)
    target = source + np.array([12.0, -4.0], dtype=np.float32)
    correspondence = Correspondence(
        source=source,
        target=target,
        distances=np.ones(len(source), dtype=np.float32),
    )
    mask = np.zeros((len(source), 1), dtype=np.uint8)
    mask[:8] = 1
    monkeypatch.setattr(
        "src.homography.cv2.findHomography",
        lambda *args, **kwargs: (translation_matrix(12.0, -4.0), mask),
    )
    with pytest.raises(StitchingError, match="inlier ratio"):
        estimate_homography(correspondence, min_inlier_ratio=0.5)

def test_rejects_homography_supported_only_by_a_small_match_cluster(monkeypatch):
    rng = np.random.default_rng(42)
    cluster = np.asarray(
        [[x, y] for x in (10, 20, 30) for y in (10, 20, 30)],
        dtype=np.float32,
    )
    outliers = rng.uniform(0, 500, size=(80, 2)).astype(np.float32)
    source = np.vstack([cluster, outliers])
    target = np.vstack([
        cluster + np.array([5.0, 3.0], dtype=np.float32),
        rng.uniform(0, 500, size=(80, 2)).astype(np.float32),
    ])
    correspondence = Correspondence(
        source=source,
        target=target,
        distances=np.ones(len(source), dtype=np.float32),
    )

    # Make the RANSAC outcome deterministic: only the compact cluster supports
    # this otherwise valid translation.
    mask = np.zeros((len(source), 1), dtype=np.uint8)
    mask[: len(cluster)] = 1
    monkeypatch.setattr(
        "src.homography.cv2.findHomography",
        lambda *args, **kwargs: (translation_matrix(5.0, 3.0), mask),
    )
    with pytest.raises(StitchingError, match="inlier ratio|cover too little"):
        estimate_homography(correspondence, min_inliers=8)
