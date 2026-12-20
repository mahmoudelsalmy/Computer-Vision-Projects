"""Tests for Hough segment handling and lane fitting."""

import numpy as np
import pytest

from lane_fitting import (
    LANE_TOP_Y_RATIO,
    classify_segments,
    draw_lanes,
    find_segments,
    fit_lane_lines,
    fit_line,
    segment_slope,
)

FRAME_HEIGHT = 360

# A left marking rises to the right (negative slope); a right marking falls to
# the right (positive slope).
LEFT_SEGMENT = [100, 300, 200, 100]
SECOND_LEFT_SEGMENT = [150, 320, 250, 120]
RIGHT_SEGMENT = [500, 300, 400, 100]


def test_segment_slope_returns_none_for_a_vertical_segment():
    assert segment_slope([100, 300, 100, 100]) is None


def test_segment_slope_is_dy_over_dx():
    assert segment_slope(LEFT_SEGMENT) == pytest.approx(-2.0)
    assert segment_slope(RIGHT_SEGMENT) == pytest.approx(2.0)


def test_classify_segments_splits_by_slope_sign():
    left, right = classify_segments([LEFT_SEGMENT, RIGHT_SEGMENT, SECOND_LEFT_SEGMENT])
    assert left == [LEFT_SEGMENT, SECOND_LEFT_SEGMENT]
    assert right == [RIGHT_SEGMENT]


def test_classify_segments_drops_vertical_segments():
    left, right = classify_segments([[100, 300, 100, 100]])
    assert left == []
    assert right == []


def test_classify_segments_handles_an_empty_list():
    assert classify_segments([]) == ([], [])


def test_fit_line_returns_none_for_an_empty_group():
    assert fit_line([], FRAME_HEIGHT) is None


def test_fit_line_recovers_a_known_line():
    # Both segments lie on x = 200 - 0.5 * (y - 300), a left marking.
    segments = [[200, 300, 250, 200], [250, 200, 300, 100]]
    x_bottom, y_bottom, x_top, y_top = fit_line(segments, FRAME_HEIGHT)
    assert y_bottom == FRAME_HEIGHT
    assert y_top == int(LANE_TOP_Y_RATIO * FRAME_HEIGHT)
    assert x_bottom == pytest.approx(170, abs=1)
    assert x_top == pytest.approx(242, abs=1)


def test_fit_line_returns_none_for_a_horizontal_group():
    assert fit_line([[10, 300, 200, 300]], FRAME_HEIGHT) is None


def test_fit_lane_lines_with_only_the_left_side_present():
    left, right = fit_lane_lines([LEFT_SEGMENT, SECOND_LEFT_SEGMENT], FRAME_HEIGHT)
    assert left is not None
    assert right is None


def test_fit_lane_lines_with_only_the_right_side_present():
    left, right = fit_lane_lines([RIGHT_SEGMENT], FRAME_HEIGHT)
    assert left is None
    assert right is not None


def test_fit_lane_lines_returns_nothing_when_there_are_no_segments():
    assert fit_lane_lines(np.empty((0, 4), dtype=np.int32), FRAME_HEIGHT) == (None, None)


def test_find_segments_returns_an_empty_array_for_a_blank_edge_map():
    segments = find_segments(np.zeros((FRAME_HEIGHT, 640), dtype=np.uint8))
    assert segments.shape == (0, 4)


def test_draw_lanes_skips_missing_lines_and_leaves_the_input_untouched():
    frame = np.zeros((FRAME_HEIGHT, 640, 3), dtype=np.uint8)
    overlay = draw_lanes(frame, (None, (500, FRAME_HEIGHT, 400, 216)))
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(overlay) > 0


def test_draw_lanes_marks_single_channel_frames():
    frame = np.zeros((FRAME_HEIGHT, 640), dtype=np.uint8)
    overlay = draw_lanes(frame, [(500, FRAME_HEIGHT, 400, 216)])
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(overlay) > 0


def test_classify_segments_rejects_near_horizontal_false_positives():
    left, right = classify_segments([
        [10, 100, 200, 105],
        [10, 105, 200, 100],
    ])
    assert left == []
    assert right == []


def test_classify_segments_rejects_near_vertical_segments():
    left, right = classify_segments([
        [100, 300, 101, 100],
        [500, 300, 499, 100],
    ])
    assert left == []
    assert right == []


def test_classify_segments_keeps_plausible_lane_slopes():
    left, right = classify_segments([
        [100, 300, 200, 100],
        [500, 300, 400, 100],
    ])
    assert left == [[100, 300, 200, 100]]
    assert right == [[500, 300, 400, 100]]


def test_noisy_horizontal_segments_do_not_create_lane_lines():
    noise = [
        [20, 200, 180, 202],
        [220, 210, 380, 209],
        [410, 190, 600, 193],
    ]
    assert fit_lane_lines(noise, FRAME_HEIGHT) == (None, None)


def test_classify_segments_includes_configured_slope_boundaries():
    # abs(slope) == 0.3 and abs(slope) == 10.0 are accepted by the documented gate.
    left, right = classify_segments([
        [0, 30, 100, 0],       # slope -0.3
        [0, 0, 10, 100],       # slope 10.0
    ])
    assert left == [[0, 30, 100, 0]]
    assert right == [[0, 0, 10, 100]]
