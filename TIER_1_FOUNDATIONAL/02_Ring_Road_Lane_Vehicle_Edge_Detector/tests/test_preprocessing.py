"""Tests for the preprocessing stages: ROI masking, edges and input validation."""

import numpy as np
import pytest

from preprocessing import (
    ROI_BOTTOM_LEFT_X,
    ROI_BOTTOM_RIGHT_X,
    ROI_TOP_LEFT_X,
    ROI_TOP_RIGHT_X,
    ROI_TOP_Y,
    apply_roi,
    detect_edges,
    preprocess,
    roi_mask,
    roi_vertices,
    to_grayscale,
    validate_frame,
)

WIDTH, HEIGHT = 640, 360


def blank_frame():
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def test_roi_vertices_lie_inside_the_frame():
    vertices = roi_vertices(WIDTH, HEIGHT)
    assert vertices.shape == (4, 2)
    assert vertices[:, 0].min() >= 0
    assert vertices[:, 0].max() < WIDTH
    assert vertices[:, 1].min() >= 0
    assert vertices[:, 1].max() <= HEIGHT


def test_roi_vertices_match_the_configured_ratios():
    vertices = roi_vertices(WIDTH, HEIGHT)
    bottom_left, top_left, top_right, bottom_right = vertices
    assert bottom_left[0] == int(ROI_BOTTOM_LEFT_X * WIDTH)
    assert top_left[0] == int(ROI_TOP_LEFT_X * WIDTH)
    assert top_right[0] == int(ROI_TOP_RIGHT_X * WIDTH)
    assert bottom_right[0] == int(ROI_BOTTOM_RIGHT_X * WIDTH)
    assert top_left[1] == int(ROI_TOP_Y * HEIGHT)
    assert top_right[1] == int(ROI_TOP_Y * HEIGHT)
    assert bottom_left[1] == HEIGHT
    assert bottom_right[1] == HEIGHT


def test_roi_mask_keeps_the_road_region_and_clears_the_sky():
    mask = roi_mask((HEIGHT, WIDTH))
    assert mask[HEIGHT - 1, WIDTH // 2] == 255
    assert mask[int(ROI_TOP_Y * HEIGHT) - 5, WIDTH // 2] == 0
    assert mask[0, WIDTH // 2] == 0


def test_roi_mask_clears_pixels_beside_the_trapezoid():
    mask = roi_mask((HEIGHT, WIDTH))
    row = HEIGHT - 1
    left_edge = int(ROI_BOTTOM_LEFT_X * WIDTH)
    right_edge = int(ROI_BOTTOM_RIGHT_X * WIDTH)
    assert mask[row, left_edge + 10] == 255
    assert mask[row, left_edge - 10] == 0
    assert mask[row, right_edge - 10] == 255
    assert mask[row, right_edge + 10] == 0


def test_apply_roi_zeroes_every_edge_outside_the_trapezoid():
    edges = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    masked = apply_roi(edges)
    assert masked[HEIGHT - 1, WIDTH // 2] == 255
    assert masked[0, WIDTH // 2] == 0
    assert np.count_nonzero(masked) == np.count_nonzero(roi_mask((HEIGHT, WIDTH)))


def test_apply_roi_accepts_custom_vertices():
    edges = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    square = np.array([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]], dtype=np.int32)
    masked = apply_roi(edges, square)
    assert np.count_nonzero(masked) == HEIGHT * WIDTH


def test_detect_edges_returns_a_binary_map():
    gray = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    gray[100:200, 100:300] = 255
    edges = detect_edges(gray)
    assert edges.shape == gray.shape
    assert set(np.unique(edges)).issubset({0, 255})
    assert np.count_nonzero(edges) > 0


def test_preprocess_returns_gray_full_edges_and_roi_edges():
    gray, edges, roi_edges = preprocess(blank_frame())
    assert gray.shape == (HEIGHT, WIDTH)
    assert edges.shape == (HEIGHT, WIDTH)
    assert roi_edges.shape == (HEIGHT, WIDTH)
    assert gray.dtype == np.uint8
    assert np.count_nonzero(roi_edges) == 0


def test_to_grayscale_accepts_gray_and_bgr_input():
    gray_frame = np.full((HEIGHT, WIDTH), 40, dtype=np.uint8)
    assert to_grayscale(gray_frame).shape == (HEIGHT, WIDTH)
    assert to_grayscale(blank_frame()).shape == (HEIGHT, WIDTH)


def test_validate_frame_returns_the_frame_unchanged():
    frame = blank_frame()
    assert validate_frame(frame) is frame


def test_validate_frame_rejects_none():
    with pytest.raises(ValueError):
        validate_frame(None)


def test_validate_frame_rejects_non_array_input():
    with pytest.raises(TypeError):
        validate_frame("not a frame")


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32),
        np.zeros((2, HEIGHT, WIDTH, 3), dtype=np.uint8),
    ],
    ids=["empty", "float_dtype", "four_dimensions"],
)
def test_validate_frame_rejects_unusable_frames(frame):
    with pytest.raises(ValueError):
        validate_frame(frame)
