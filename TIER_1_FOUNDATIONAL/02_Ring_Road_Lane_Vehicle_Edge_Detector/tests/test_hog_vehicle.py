"""Tests for the HOG + linear SVM baseline."""

import cv2
import numpy as np
import pytest

from hog_vehicle import (
    DESCRIPTOR_SIZE,
    LinearSVM,
    box_iou,
    crop_box,
    descriptor,
    detect,
    detect_from_scores,
    draw_boxes,
    features,
    non_max_suppression,
    sliding_window_scores,
    train_linear_svm,
)


def random_frame(height=120, width=200, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8)


def separable_training_set(count=40, dimension=12, seed=3):
    rng = np.random.default_rng(seed)
    positives = rng.random((count, dimension)).astype(np.float32)
    positives[:, 0] += 3.0
    negatives = rng.random((count, dimension)).astype(np.float32)
    matrix = np.vstack([positives, negatives])
    labels = np.array([1] * count + [-1] * count, dtype=np.int32)
    return matrix, labels, positives, negatives


def test_descriptor_size_matches_the_documented_feature_length():
    assert descriptor().getDescriptorSize() == DESCRIPTOR_SIZE


def test_features_have_the_descriptor_shape_and_dtype():
    vector = features(random_frame())
    assert vector.shape == (DESCRIPTOR_SIZE,)
    assert vector.dtype == np.float32


def test_features_reject_an_empty_crop():
    with pytest.raises(ValueError):
        features(np.zeros((0, 0, 3), dtype=np.uint8))


def test_crop_box_returns_the_requested_region():
    frame = random_frame()
    crop = crop_box(frame, (20, 30, 60, 70))
    assert crop.shape[:2] == (40, 40)
    assert np.array_equal(crop, frame[30:70, 20:60])


def test_crop_box_clips_to_the_frame():
    frame = random_frame()
    # The box is 50x50 with a 50% margin, so the crop would be 100x100 starting at
    # (-35, -35); clipping to the frame leaves the 65x65 region at the top left.
    crop = crop_box(frame, (-10, -10, 40, 40), margin=0.5)
    assert crop is not None
    assert crop.shape[:2] == (65, 65)


def test_crop_box_returns_none_for_a_degenerate_box():
    frame = random_frame()
    assert crop_box(frame, (10, 10, 12, 12)) is None


def test_train_linear_svm_puts_positives_above_negatives():
    matrix, labels, positives, negatives = separable_training_set()
    svm = train_linear_svm(matrix, labels, c=1.0)
    assert isinstance(svm, LinearSVM)
    assert float(svm.decision(positives[:1])[0]) > 0.0
    assert float(svm.decision(negatives[:1])[0]) < 0.0


def test_train_linear_svm_is_deterministic():
    matrix, labels, _, _ = separable_training_set()
    first = train_linear_svm(matrix, labels, c=1.0)
    second = train_linear_svm(matrix, labels, c=1.0)
    assert np.allclose(first.weights, second.weights)
    assert first.bias == pytest.approx(second.bias)


def test_train_linear_svm_rejects_mismatched_lengths():
    matrix, labels, _, _ = separable_training_set()
    with pytest.raises(ValueError):
        train_linear_svm(matrix, labels[:-1], c=1.0)


def test_box_iou_of_identical_and_disjoint_boxes():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_non_max_suppression_keeps_the_strongest_of_two_overlapping_boxes():
    kept = non_max_suppression([(0, 0, 20, 20), (2, 2, 22, 22)], np.array([0.9, 0.5]))
    assert kept == [((0, 0, 20, 20), 0.9)]


def test_non_max_suppression_keeps_separate_boxes():
    kept = non_max_suppression([(0, 0, 20, 20), (100, 0, 120, 20)], np.array([0.6, 0.9]))
    assert [box for box, _ in kept] == [(100, 0, 120, 20), (0, 0, 20, 20)]


def test_non_max_suppression_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        non_max_suppression([(0, 0, 1, 1)], np.array([0.5, 0.6]))


def test_detect_from_scores_applies_the_threshold():
    boxes = [(0, 0, 10, 10), (100, 0, 110, 10)]
    scores = np.array([0.2, 0.9])
    kept_boxes, kept_scores = detect_from_scores(boxes, scores, threshold=0.5)
    assert kept_boxes == [(100, 0, 110, 10)]
    assert kept_scores == [pytest.approx(0.9)]


def test_detect_from_scores_caps_the_number_of_suppressed_windows():
    boxes = [(index * 20, 0, index * 20 + 10, 10) for index in range(10)]
    scores = np.arange(10, dtype=np.float32)
    kept_boxes, _ = detect_from_scores(boxes, scores, threshold=0.0, max_windows=3)
    assert len(kept_boxes) == 3
    assert kept_boxes[0] == boxes[9]


def test_sliding_window_scores_returns_windows_inside_the_frame():
    frame = random_frame()
    matrix, labels, positives, negatives = separable_training_set(dimension=DESCRIPTOR_SIZE)
    svm = train_linear_svm(matrix, labels, c=1.0)
    boxes, scores = sliding_window_scores(frame, svm)
    assert len(boxes) == len(scores)
    assert len(boxes) > 0
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= frame.shape[1]
        assert 0 <= y1 < y2 <= frame.shape[0]


def test_detect_returns_nothing_on_a_blank_frame_at_a_high_threshold():
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    matrix, labels, _, _ = separable_training_set(dimension=DESCRIPTOR_SIZE)
    svm = train_linear_svm(matrix, labels, c=1.0)
    boxes, scores = detect(frame, svm, threshold=1e6)
    assert boxes == []
    assert scores == []


def test_draw_boxes_leaves_the_input_untouched():
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    overlay = draw_boxes(frame, [(10, 10, 60, 50)], [0.7])
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(overlay) > 0
