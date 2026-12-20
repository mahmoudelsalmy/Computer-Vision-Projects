"""Tests for the vehicle-edge stage: edge maps, side edges, boxes, scoring, CLI."""

import cv2
import numpy as np
import pytest

import benchmark_vehicles
from main import build_parser, detect_vehicles, process_video
from vehicle_edges import (
    HEIGHT_WIDTH_RATIO,
    REFERENCE_WIDTH_PX,
    SCORE_THRESHOLD,
    SideEdge,
    box_containment,
    box_iou,
    candidate_boxes,
    detect_vehicle_edges,
    draw_vehicles,
    expected_bottom_row,
    frame_scale,
    horizontal_support,
    interior_contrast,
    longest_vertical_run,
    non_max_suppression,
    oriented_edge_maps,
    side_edges,
    side_support,
    vehicle_roi_mask,
    vertical_edge_mask,
)

WIDTH, HEIGHT = 640, 360


def blank_frame():
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def blank_gray():
    return np.zeros((HEIGHT, WIDTH), dtype=np.uint8)


def vertical_bar(gray, column, top, bottom, value=220, width=2):
    gray[top:bottom, column : column + width] = value
    return gray


def single_vehicle_frame(seed=3, range_bounds=(11.0, 13.0)):
    """Render one synthetic traffic scene with exactly one vehicle."""
    rng = np.random.default_rng(seed)
    scene = benchmark_vehicles.TrafficScene(
        lane=benchmark_vehicles.benchmark.Scene(
            lateral_offset_m=0.0,
            heading_deg=0.0,
            light_scale=1.0,
            light_offset=0.0,
            noise_sigma=2.0,
            dashed=False,
            occluded_side=None,
        ),
        vehicles=[benchmark_vehicles.Vehicle(lateral_m=0.0, range_m=range_bounds[0], body_tone=30)],
    )
    return benchmark_vehicles.render_traffic_scene(rng, scene), scene


# --- ROI and edge maps -----------------------------------------------------


def test_vehicle_roi_mask_keeps_the_road_and_clears_the_sky():
    mask = vehicle_roi_mask((HEIGHT, WIDTH))
    assert mask[HEIGHT - 1, WIDTH // 2] == 255
    assert mask[0, WIDTH // 2] == 0
    assert mask.shape == (HEIGHT, WIDTH)


def test_vehicle_roi_mask_starts_above_the_horizon_row():
    mask = vehicle_roi_mask((HEIGHT, WIDTH))
    first_road_row = int(np.flatnonzero(mask.max(axis=1) > 0)[0])
    assert first_road_row < HEIGHT // 2


def test_oriented_edge_maps_split_a_vertical_edge_into_the_vertical_map():
    gray = vertical_bar(blank_gray(), 300, 100, 300)
    vertical, horizontal = oriented_edge_maps(gray)
    assert vertical.shape == gray.shape
    assert vertical.dtype == np.uint8
    assert vertical[100:300, 298:305].max() > 100
    assert horizontal[100:300, 298:305].max() < vertical[100:300, 298:305].max()


def test_oriented_edge_maps_put_a_horizontal_edge_in_the_horizontal_map():
    gray = blank_gray()
    gray[200:202, 100:500] = 220
    vertical, horizontal = oriented_edge_maps(gray)
    assert horizontal[195:210, 200:400].max() > 100
    assert vertical[195:210, 200:400].max() < horizontal[195:210, 200:400].max()


def test_vertical_edge_mask_thresholds_and_closes_small_gaps():
    gray = vertical_bar(blank_gray(), 300, 100, 170)
    gray[140:142, 300:302] = 0  # a short gap inside the edge
    vertical, _ = oriented_edge_maps(gray)
    binary = vertical_edge_mask(vertical, threshold=60, close_kernel=(7, 1))
    column = binary[:, 300:302].max(axis=1)
    assert column[102:168].min() == 255


def test_vertical_edge_mask_without_closing_keeps_the_gap():
    gray = vertical_bar(blank_gray(), 300, 100, 170)
    gray[140:142, 300:302] = 0
    vertical, _ = oriented_edge_maps(gray)
    binary = vertical_edge_mask(vertical, threshold=60, close_kernel=None)
    assert binary[141, 300:302].max() == 0


# --- Side edges ------------------------------------------------------------


def test_longest_vertical_run_reports_the_tallest_column():
    component = np.zeros((20, 5), dtype=np.uint8)
    component[2:18, 1] = 1
    component[4:9, 3] = 1
    assert longest_vertical_run(component) == (1, 2, 17)


def test_longest_vertical_run_returns_none_for_an_empty_component():
    assert longest_vertical_run(np.zeros((10, 4), dtype=np.uint8)) is None


def test_side_edges_finds_a_tall_bar_with_its_column_and_rows():
    gray = vertical_bar(blank_gray(), 320, 200, 260)
    vertical, _ = oriented_edge_maps(gray)
    edges = side_edges(vertical, vehicle_roi_mask(gray.shape), threshold=60, min_run=12)
    assert len(edges) == 1
    assert abs(edges[0].column - 320) <= 2
    assert edges[0].top == pytest.approx(200, abs=2)
    assert edges[0].bottom == pytest.approx(259, abs=2)


def test_side_edges_ignores_runs_shorter_than_the_minimum():
    gray = vertical_bar(blank_gray(), 320, 200, 208)
    vertical, _ = oriented_edge_maps(gray)
    assert side_edges(vertical, vehicle_roi_mask(gray.shape), threshold=60, min_run=12) == []


def test_side_edges_ignores_runs_that_reach_the_bottom_of_the_frame():
    gray = vertical_bar(blank_gray(), 320, 200, HEIGHT)
    vertical, _ = oriented_edge_maps(gray)
    assert side_edges(vertical, vehicle_roi_mask(gray.shape), threshold=60, min_run=12) == []


def test_side_edges_are_ordered_left_to_right():
    gray = vertical_bar(blank_gray(), 200, 200, 260)
    vertical_bar(gray, 400, 200, 260)
    vertical, _ = oriented_edge_maps(gray)
    edges = side_edges(vertical, vehicle_roi_mask(gray.shape), threshold=60, min_run=12)
    assert [edge.column for edge in edges] == sorted(edge.column for edge in edges)
    assert len(edges) == 2


# --- Candidate geometry ----------------------------------------------------


def edge(column, top, bottom):
    return SideEdge(column=column, top=top, bottom=bottom, strength=200.0)


def test_candidate_boxes_pair_two_edges_with_the_expected_height():
    edges = [edge(300, 180, 219), edge(350, 180, 219)]
    boxes = candidate_boxes(edges)
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert (x1, x2) == (300, 350)
    assert y2 == 219
    assert (y2 - y1) == pytest.approx(50 * HEIGHT_WIDTH_RATIO, abs=1)


def test_candidate_boxes_reject_a_pair_that_is_too_narrow():
    assert candidate_boxes([edge(300, 180, 219), edge(310, 180, 219)]) == []


def test_candidate_boxes_reject_a_pair_that_is_too_wide():
    assert candidate_boxes([edge(100, 180, 219), edge(500, 180, 219)]) == []


def test_candidate_boxes_reject_edges_that_do_not_stand_on_the_same_row():
    assert candidate_boxes([edge(300, 120, 160), edge(350, 200, 240)]) == []


def test_candidate_boxes_reject_edges_whose_length_disagrees_with_the_width():
    # A 50 px wide box should be about 42 px tall; a 10 px edge is not a side.
    assert candidate_boxes([edge(300, 200, 210), edge(350, 200, 210)]) == []


def test_candidate_boxes_reject_a_pair_with_no_vertical_overlap():
    assert candidate_boxes([edge(300, 100, 150), edge(350, 160, 210)]) == []


def test_expected_bottom_row_follows_the_camera_geometry():
    # 50 px wide, 1.4 m camera, 1.8 m vehicle: 0.778 * 50 px below the horizon.
    assert expected_bottom_row(50, 180.0) == pytest.approx(180 + 50 * 1.4 / 1.8)


def test_candidate_boxes_accept_a_box_on_the_predicted_contact_row():
    bottom = int(round(expected_bottom_row(50, 180.0)))
    boxes = candidate_boxes(
        [edge(300, bottom - 42, bottom), edge(350, bottom - 42, bottom)],
        horizon_row=180.0,
    )
    assert len(boxes) == 1
    assert boxes[0][3] == bottom


def test_candidate_boxes_reject_a_box_far_from_the_predicted_contact_row():
    boxes = candidate_boxes(
        [edge(300, 100, 140), edge(350, 100, 140)],
        horizon_row=180.0,
    )
    assert boxes == []


def test_candidate_boxes_without_a_horizon_skip_the_road_plane_check():
    boxes = candidate_boxes([edge(300, 100, 140), edge(350, 100, 140)])
    assert len(boxes) == 1


# --- Overlap and suppression ----------------------------------------------


def test_box_iou_of_identical_boxes_is_one():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_box_iou_of_disjoint_boxes_is_zero():
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_box_iou_matches_a_known_overlap():
    # 10x10 and 10x10 overlapping in a 5x10 strip: 50 / 150.
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_box_containment_of_an_inner_box_is_one():
    assert box_containment((2, 2, 8, 8), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_non_max_suppression_keeps_the_stronger_of_two_overlapping_boxes():
    kept = non_max_suppression([(0, 0, 20, 20), (2, 2, 22, 22)], [0.9, 0.5])
    assert kept == [((0, 0, 20, 20), 0.9)]


def test_non_max_suppression_drops_a_box_inside_a_stronger_one():
    kept = non_max_suppression([(0, 0, 40, 40), (10, 10, 20, 20)], [0.8, 0.7])
    assert [box for box, _ in kept] == [(0, 0, 40, 40)]


def test_non_max_suppression_keeps_separate_boxes():
    kept = non_max_suppression([(0, 0, 20, 20), (100, 0, 120, 20)], [0.6, 0.9])
    assert [box for box, _ in kept] == [(100, 0, 120, 20), (0, 0, 20, 20)]


def test_non_max_suppression_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        non_max_suppression([(0, 0, 1, 1)], [])


# --- Scoring terms ---------------------------------------------------------


def test_side_support_is_high_on_a_drawn_rectangle():
    gray = blank_gray()
    cv2.rectangle(gray, (300, 180), (350, 220), 255, 2)
    vertical, _ = oriented_edge_maps(gray)
    assert side_support(vertical, (300, 180, 350, 220)) > 0.5


def test_side_support_is_zero_on_an_empty_image():
    vertical, _ = oriented_edge_maps(blank_gray())
    assert side_support(vertical, (300, 180, 350, 220)) == 0.0


def test_horizontal_support_is_high_on_a_drawn_rectangle():
    gray = blank_gray()
    cv2.rectangle(gray, (300, 180), (350, 220), 255, 2)
    _, horizontal = oriented_edge_maps(gray)
    assert horizontal_support(horizontal, (300, 180, 350, 220)) > 0.5


def test_interior_contrast_is_high_for_a_block_on_a_different_background():
    gray = np.full((HEIGHT, WIDTH), 60, dtype=np.uint8)
    gray[180:220, 300:350] = 200
    assert interior_contrast(gray, (300, 180, 350, 220)) > 0.3


def test_interior_contrast_is_zero_on_uniform_road():
    gray = np.full((HEIGHT, WIDTH), 60, dtype=np.uint8)
    assert interior_contrast(gray, (300, 180, 350, 220)) == pytest.approx(0.0, abs=0.01)


# --- Whole-frame detection -------------------------------------------------


def test_frame_scale_maps_the_reference_width_to_one():
    assert frame_scale(REFERENCE_WIDTH_PX) == pytest.approx(1.0)
    assert frame_scale(1280) == pytest.approx(2.0)


def test_detect_vehicle_edges_rejects_a_non_grayscale_frame():
    with pytest.raises(ValueError):
        detect_vehicle_edges(blank_frame())


def test_detect_vehicle_edges_returns_nothing_on_a_blank_frame():
    detection = detect_vehicle_edges(blank_gray())
    assert detection.boxes == []
    assert detection.detected is False
    assert detection.vertical_edges.shape == (HEIGHT, WIDTH)


def test_detect_vehicle_edges_finds_a_rendered_vehicle():
    frame, scene = single_vehicle_frame()
    detection = detect_vehicle_edges(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert detection.detected
    ground_truth = scene.boxes[0]
    assert max(box_iou(ground_truth, box) for box in detection.boxes) > 0.5
    assert all(score >= SCORE_THRESHOLD for score in detection.scores)


def test_detect_vehicle_edges_finds_nothing_on_a_vehicle_free_scene():
    rng = np.random.default_rng(11)
    scene = benchmark_vehicles.sample_traffic_scene(rng, "empty")
    frame = benchmark_vehicles.render_traffic_scene(rng, scene)
    detection = detect_vehicle_edges(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert detection.boxes == []


def test_detect_vehicle_edges_handles_a_frame_of_another_size():
    frame, _ = single_vehicle_frame()
    resized = cv2.resize(frame, (1280, 720))
    detection = detect_vehicle_edges(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
    assert detection.vertical_edges.shape == (720, 1280)


# --- Drawing and the entry points -----------------------------------------


def test_draw_vehicles_leaves_the_input_untouched():
    frame = blank_frame()
    overlay = draw_vehicles(frame, [(10, 10, 40, 40)], [0.8])
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(overlay) > 0


def test_draw_vehicles_marks_single_channel_frames():
    frame = blank_gray()
    overlay = draw_vehicles(frame, [(10, 10, 40, 40)], [0.8])
    assert np.count_nonzero(frame) == 0
    assert np.count_nonzero(overlay) > 0


def test_detect_vehicles_returns_an_overlay_and_boxes():
    frame, _ = single_vehicle_frame()
    detection = detect_vehicles(frame)
    assert detection.overlay.shape == frame.shape
    assert detection.detected
    assert len(detection.boxes) == len(detection.scores)


def test_detect_vehicles_rejects_an_empty_frame():
    with pytest.raises(ValueError):
        detect_vehicles(np.zeros((0, 0, 3), dtype=np.uint8))


def test_detect_vehicles_accepts_a_single_channel_frame():
    detection = detect_vehicles(blank_gray())
    assert detection.overlay.shape == (HEIGHT, WIDTH)
    assert detection.detected is False


def test_parser_accepts_lanes_only():
    assert build_parser().parse_args(["clip.mp4"]).lanes_only is False
    assert build_parser().parse_args(["clip.mp4", "--lanes-only"]).lanes_only is True


def test_process_video_annotates_vehicles_unless_lanes_only(tmp_path):
    frame, _ = single_vehicle_frame()
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(frame)
    writer.release()

    both = tmp_path / "both.mp4"
    lanes_only = tmp_path / "lanes.mp4"
    assert process_video(str(source), str(both)) == 2
    assert process_video(str(source), str(lanes_only), lanes_only=True) == 2
    assert both.exists() and lanes_only.exists()
    assert both.stat().st_size > lanes_only.stat().st_size
