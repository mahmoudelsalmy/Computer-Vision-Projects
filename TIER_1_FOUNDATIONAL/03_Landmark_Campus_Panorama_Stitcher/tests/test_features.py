"""Tests for feature detection and ratio-test matching."""

import cv2
import numpy as np
import pytest

from src.errors import StitchingError
from src.features import detect_features, match_features, to_gray
from tests.synthetic import crop, textured_scene


def test_ratio_test_matching_recovers_known_shift():
    scene = textured_scene(900, 700, seed=1)
    left = crop(scene, 100, 100, 400, 300)
    right = crop(scene, 140, 125, 400, 300)

    correspondence = match_features(detect_features(left), detect_features(right))

    assert len(correspondence) >= 50, f"only {len(correspondence)} matches"
    displacement = correspondence.target - correspondence.source
    median = np.median(displacement, axis=0)
    # The right crop starts 40 px right and 25 px down inside the scene, so the
    # same scene point sits 40 px further left and 25 px further up in that view.
    assert np.allclose(median, [-40.0, -25.0], atol=1.5), median

    consistent = np.linalg.norm(displacement - median, axis=1) < 3.0
    assert consistent.mean() > 0.85, f"only {consistent.mean():.0%} of matches agree with the shift"


def test_detect_features_returns_points_and_descriptors():
    features = detect_features(textured_scene(400, 300, seed=2), n_features=1500)
    assert len(features) > 100
    assert features.descriptors.shape == (len(features), 32)
    assert features.descriptors.dtype == np.uint8
    assert features.points.shape == (len(features), 2)


def test_flat_image_yields_no_descriptors_and_no_matches():
    flat = np.full((200, 200, 3), 128, dtype=np.uint8)
    features = detect_features(flat)
    assert len(features) == 0
    assert features.descriptors is None
    assert len(match_features(features, detect_features(textured_scene(200, 200)))) == 0


def test_ratio_must_be_a_valid_fraction():
    features = detect_features(textured_scene(300, 200, seed=3))
    with pytest.raises(ValueError):
        match_features(features, features, ratio=1.0)
    with pytest.raises(ValueError):
        match_features(features, features, ratio=0.0)


def test_to_gray_accepts_three_channel_and_four_channel_images():
    colour = textured_scene(120, 90, seed=4)
    assert to_gray(colour).shape == (90, 120)
    assert to_gray(cv2.cvtColor(colour, cv2.COLOR_BGR2BGRA)).shape == (90, 120)
    grey = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    assert to_gray(grey).shape == (90, 120)


def test_to_gray_rejects_non_8bit_input():
    with pytest.raises(StitchingError):
        to_gray(np.zeros((50, 50, 3), dtype=np.float32))
