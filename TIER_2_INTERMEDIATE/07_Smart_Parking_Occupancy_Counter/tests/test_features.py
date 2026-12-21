"""Tests for per-bay feature extraction."""

import numpy as np
import pytest

from parking_occupancy.features import FEATURE_NAMES, FrameContext, FrameError, extract_features
from parking_occupancy.rois import BayRoi

from synthetic import EMPTY_BAY, OCCUPIED_BAY, make_frame


def test_feature_vector_has_the_documented_order():
    frame = make_frame(occupied=True)
    roi = BayRoi("bay_001", OCCUPIED_BAY)
    features = extract_features(frame, roi)
    assert features.as_vector() == [features.edge_density, features.gradient_mean,
                                    features.intensity_std, features.intensity_p90]
    assert len(features.as_vector()) == len(FEATURE_NAMES)


def test_occupied_bay_has_less_edge_structure_than_an_empty_one():
    frame = make_frame(occupied=True, empty=True)
    context = FrameContext(frame)
    occupied = context.features(BayRoi("occupied", OCCUPIED_BAY))
    empty = context.features(BayRoi("empty", EMPTY_BAY))
    assert occupied.mask_area > 0 and empty.mask_area > 0
    assert empty.edge_density > occupied.edge_density
    assert empty.gradient_mean > occupied.gradient_mean


def test_features_are_stable_under_small_noise():
    roi = BayRoi("bay_001", OCCUPIED_BAY)
    scores = [extract_features(make_frame(occupied=True, seed=seed), roi).edge_density
              for seed in range(5)]
    assert max(scores) - min(scores) < 0.02


def test_frame_context_accepts_grayscale_frames():
    gray = make_frame(occupied=True)[:, :, 0]
    features = FrameContext(gray).features(BayRoi("bay_001", OCCUPIED_BAY))
    assert features.mask_area > 0


def test_none_frame_is_rejected():
    with pytest.raises(FrameError, match="None"):
        FrameContext(None)


def test_empty_frame_is_rejected():
    with pytest.raises(FrameError, match="empty"):
        FrameContext(np.zeros((0, 0, 3), dtype=np.uint8))


def test_frame_with_unsupported_shape_is_rejected():
    with pytest.raises(FrameError, match="unsupported shape"):
        FrameContext(np.zeros((10, 10, 5), dtype=np.uint8))
