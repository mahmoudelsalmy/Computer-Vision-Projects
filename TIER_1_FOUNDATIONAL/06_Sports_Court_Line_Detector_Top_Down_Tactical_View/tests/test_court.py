"""Tests for the court model and its canonical rendering."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import court
import geometry


def test_canvas_keeps_the_true_court_aspect_ratio():
    for scale in (20, 40, 60):
        width, height = court.canvas_size(scale)
        assert width / height == pytest.approx(court.ASPECT_RATIO, rel=0.01)


def test_canvas_size_rejects_non_positive_scale():
    with pytest.raises(ValueError):
        court.canvas_size(0)


def test_court_dimensions_match_the_regulation():
    assert court.COURT_LENGTH_M == pytest.approx(23.77)
    assert court.COURT_WIDTH_M == pytest.approx(10.97)
    assert court.SINGLES_WIDTH_M == pytest.approx(8.23)
    assert court.SERVICE_LINE_FROM_NET_M == pytest.approx(6.40)
    assert court.SINGLES_OFFSET_M == pytest.approx(1.37)


def test_template_has_paint_on_every_modelled_line():
    pixels_per_metre = 40
    template = court.render_court_template(pixels_per_metre)
    assert template.shape[:2] == (court.canvas_size(pixels_per_metre)[1],
                                  court.canvas_size(pixels_per_metre)[0])
    gray = template.mean(axis=2)
    for start, end in court.court_segments():
        for fraction in (0.2, 0.5, 0.8):
            x = start[0] + fraction * (end[0] - start[0])
            y = start[1] + fraction * (end[1] - start[1])
            column = int(round(x * pixels_per_metre))
            row = int(round(y * pixels_per_metre))
            patch = gray[max(0, row - 1):row + 2, max(0, column - 1):column + 2]
            assert patch.max() > 150, f"no paint near {(x, y)}"


def test_labelled_mask_has_one_label_per_scoring_line():
    mask = court.labelled_line_mask(20, margin_px=2)
    labels = set(np.unique(mask).tolist())
    assert 0 in labels
    assert labels - {0} == set(range(1, len(court.scoring_segments()) + 1))


def test_labelled_mask_keeps_boundary_lines_inside_the_canvas():
    mask = court.labelled_line_mask(20, margin_px=2)
    width, height = court.canvas_size(20)
    assert mask.shape == (height + 4, width + 4)
    # Every label must be present, including the four boundary lines.
    for label in range(1, len(court.scoring_segments()) + 1):
        assert np.count_nonzero(mask == label) > 10


def test_model_to_world_matrix_inverts_the_mask_mapping():
    pixels_per_metre, margin = 20, 2
    matrix = court.model_to_world_matrix(pixels_per_metre, margin)
    metres = geometry.apply_homography(matrix, [[margin, margin],
                                                [margin + 23.77 * pixels_per_metre,
                                                 margin + 10.97 * pixels_per_metre]])
    assert metres[0] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert metres[1] == pytest.approx([court.COURT_LENGTH_M, court.COURT_WIDTH_M], abs=1e-9)


def test_canvas_corner_points_are_ordered_tl_tr_br_bl():
    corners = court.canvas_corner_points(40)
    assert corners[0].tolist() == [0.0, 0.0]
    assert corners[1][1] == 0.0 and corners[1][0] > 0
    assert corners[3][0] == 0.0 and corners[3][1] > 0
