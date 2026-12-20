"""Tests for the CORD v2 real-data helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cord  # noqa: E402


def test_quad_from_words_takes_the_union_of_word_quads():
    words = [
        {"quad": {"x1": 10, "y1": 20, "x2": 40, "y2": 20, "x3": 40, "y3": 34, "x4": 10, "y4": 34}, "text": "A"},
        {"quad": {"x1": 50, "y1": 22, "x2": 90, "y2": 22, "x3": 90, "y3": 36, "x4": 50, "y4": 36}, "text": "B"},
    ]
    quad = cord.quad_from_words(words)
    assert quad is not None
    assert quad.shape == (4, 2)
    # Top-left of the union is the top-left of the first word.
    assert tuple(quad[0]) == (10.0, 20.0)
    # Bottom-right is the bottom-right of the second word.
    assert tuple(quad[2]) == (90.0, 36.0)


def test_quad_from_words_rejects_degenerate_input():
    assert cord.quad_from_words([]) is None
    single = [{"quad": {"x1": 1, "y1": 1, "x2": 1, "y2": 1, "x3": 1, "y3": 1, "x4": 1, "y4": 1}}]
    assert cord.quad_from_words(single) is None


def test_normalise_text_strips_punctuation_and_case():
    assert cord.normalise_text("  Total: 45,500  ") == "TOTAL 45 500"
    assert cord.normalise_text("") == ""


def test_character_error_rate_counts_edits_over_reference_length():
    assert cord.character_error_rate("TOTAL 45", "TOTAL 45") == 0.0
    assert cord.character_error_rate("TOTAL", "TOTL") == 0.2
    assert cord.character_error_rate("TOTAL", "") == 1.0
    # Punctuation and case are normalised away before comparing.
    assert cord.character_error_rate("Total: 45,500", "total 45 500") == 0.0


def test_tilt_degrees_recovers_a_known_slope():
    # Three points on a line rising 10 px over 100 px (y down: descending right).
    points = [(0.0, 0.0), (50.0, 5.0), (100.0, 10.0)]
    assert abs(cord.tilt_degrees(points) - 5.71) < 0.05
    assert cord.tilt_degrees([(1.0, 1.0)]) is None


def test_word_centres_averages_the_four_corners():
    words = [{"quad": {"x1": 0, "y1": 0, "x2": 10, "y2": 0, "x3": 10, "y3": 6, "x4": 0, "y4": 6}}]
    centres = cord.word_centres(words)
    assert centres == [(5.0, 3.0)]
