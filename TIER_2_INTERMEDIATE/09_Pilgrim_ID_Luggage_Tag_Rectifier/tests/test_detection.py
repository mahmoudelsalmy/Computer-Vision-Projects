"""Corner detection on rendered cards, and behaviour when there is no card."""

from __future__ import annotations

import numpy as np
import pytest

from tagrect.detection import (
    DetectionResult,
    detect_tag_corners,
    detection_overlay,
    snap_edges_to_gradient,
)
from tagrect.errors import DetectionError
from tagrect.geometry import is_convex, order_quad, quad_aspect
from tagrect.synthetic import render_card, render_scene


def corner_error(detected: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(order_quad(detected) - order_quad(truth), axis=1).mean())


def test_detects_a_clean_card_within_a_few_pixels(clean_card_scene):
    result = detect_tag_corners(clean_card_scene["image"])
    assert isinstance(result, DetectionResult)
    assert is_convex(result.quad)
    assert corner_error(result.quad, clean_card_scene["quad"]) < 3.0


def test_detected_quad_keeps_the_card_aspect_ratio(clean_card_scene):
    result = detect_tag_corners(clean_card_scene["image"])
    truth_aspect = quad_aspect(clean_card_scene["quad"])
    assert quad_aspect(result.quad) == pytest.approx(truth_aspect, rel=0.15)


def test_detection_survives_a_mild_colour_cast_and_shadow():
    rng = np.random.default_rng(11)
    card, _, _ = render_card(rng, width=420, lines=["SALMA FATHY", "ID 998877"])
    image, quad, _ = render_scene(card, rng, scene_size=(560, 760), severity=0.4)
    result = detect_tag_corners(image)
    assert corner_error(result.quad, quad) < 8.0


def test_detection_reports_the_evidence_it_used(clean_card_scene):
    result = detect_tag_corners(clean_card_scene["image"])
    payload = result.as_dict()
    assert payload["method"]
    assert 0.0 < payload["area_ratio"] < 1.0
    assert 0.5 <= payload["fill_ratio"] <= 1.02
    assert 0.0 <= payload["contrast"] <= 1.0


def test_uniform_image_has_no_card_to_find():
    blank = np.full((320, 420, 3), 127, np.uint8)
    with pytest.raises(DetectionError):
        detect_tag_corners(blank)


def test_empty_image_is_rejected():
    with pytest.raises(DetectionError):
        detect_tag_corners(np.zeros((0, 0, 3), np.uint8))


def test_grayscale_input_is_accepted(clean_card_scene):
    import cv2

    gray = cv2.cvtColor(clean_card_scene["image"], cv2.COLOR_BGR2GRAY)
    result = detect_tag_corners(gray)
    assert corner_error(result.quad, clean_card_scene["quad"]) < 3.0


def test_gradient_snapping_keeps_an_already_correct_quad(clean_card_scene):
    quad = clean_card_scene["quad"]
    snapped = snap_edges_to_gradient(clean_card_scene["image"], quad, radius=8.0)
    if snapped is not None:
        # Snapping is only accepted when the boundary support improves, so an
        # already correct quad may move by at most a small amount.
        assert corner_error(snapped, quad) < 4.0


def test_overlay_preserves_the_source_image(clean_card_scene):
    source = clean_card_scene["image"].copy()
    overlay = detection_overlay(clean_card_scene["image"], clean_card_scene["quad"])
    assert overlay.shape == source.shape
    assert not np.array_equal(overlay, source)
    assert np.array_equal(clean_card_scene["image"], source)
