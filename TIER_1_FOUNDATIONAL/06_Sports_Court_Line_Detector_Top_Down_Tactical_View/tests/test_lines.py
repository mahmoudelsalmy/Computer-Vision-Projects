"""Tests for line extraction and merging."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import court
import lines


def test_line_mask_finds_the_painted_lines_of_a_rendered_court():
    image = court.render_court_template(40, noise_sigma=2.0, rng=np.random.default_rng(3))
    mask = lines.build_line_mask(image)
    assert mask.dtype == np.uint8
    assert 0.01 < np.count_nonzero(mask) / mask.size < 0.25

    # Every modelled line should be covered somewhere along its length.
    height, width = mask.shape
    for start, end in court.scoring_segments():
        hits = 0
        for fraction in np.linspace(0.2, 0.8, 9):
            # Boundary lines sit on the last row or column of the canvas.
            x = min(int(round((start[0] + fraction * (end[0] - start[0])) * 40)), width - 1)
            y = min(int(round((start[1] + fraction * (end[1] - start[1])) * 40)), height - 1)
            if mask[y, x]:
                hits += 1
        assert hits >= 6


def test_line_mask_is_empty_on_a_flat_surface():
    image = np.full((240, 320, 3), 90, dtype=np.uint8)
    mask = lines.build_line_mask(image)
    assert np.count_nonzero(mask) < 0.02 * mask.size


def test_build_line_mask_rejects_empty_input():
    with pytest.raises(ValueError):
        lines.build_line_mask(np.zeros((0, 0, 3), dtype=np.uint8))


def test_merge_segments_recovers_one_line_from_many_fragments():
    segments = np.array([
        [10.0, 100.0, 60.0, 100.0],
        [70.0, 100.0, 130.0, 100.0],
        [140.0, 100.0, 200.0, 100.0],
        [300.0, 40.0, 300.0, 120.0],
    ])
    merged = lines.merge_segments(segments)
    assert len(merged) == 2
    horizontal = max(merged, key=lambda line: line.support)
    assert abs(horizontal.rho - 100.0) < 1.0
    assert np.degrees(horizontal.theta) == pytest.approx(90.0, abs=1.0)
    assert horizontal.support == pytest.approx(170.0)


def test_merge_segments_keeps_near_parallel_lines_apart():
    # Two sidelines 40 px apart must not collapse into one line.
    segments = np.array([[10.0, 100.0, 200.0, 100.0], [10.0, 140.0, 200.0, 140.0]])
    merged = lines.merge_segments(segments)
    assert len(merged) == 2


def test_merge_segments_returns_nothing_for_empty_input():
    assert lines.merge_segments(np.empty((0, 4))) == []


def test_line_intersection_of_parallel_lines_is_none():
    first = lines.Line(theta=np.pi / 2, rho=10.0, support=100.0)
    second = lines.Line(theta=np.pi / 2, rho=40.0, support=100.0)
    assert first.intersect(second) is None


def test_extract_segments_on_empty_mask_returns_empty_array():
    segments = lines.extract_segments(np.zeros((100, 100), dtype=np.uint8))
    assert segments.shape == (0, 4)
