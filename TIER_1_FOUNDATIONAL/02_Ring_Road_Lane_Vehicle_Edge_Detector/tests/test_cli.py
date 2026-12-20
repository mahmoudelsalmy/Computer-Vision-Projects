"""Tests for the detection entry point and the command-line path."""

import cv2
import numpy as np
import pytest

import benchmark
from main import DEFAULT_OUTPUT, build_parser, detect_lanes, main

WIDTH, HEIGHT = 640, 360


def blank_frame():
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def test_detect_lanes_reports_nothing_on_a_blank_frame():
    detection = detect_lanes(blank_frame())
    assert detection.overlay.shape == (HEIGHT, WIDTH, 3)
    assert detection.left_line is None
    assert detection.right_line is None
    assert detection.detected is False
    assert np.count_nonzero(detection.overlay) == 0


def test_detect_lanes_rejects_an_empty_frame():
    with pytest.raises(ValueError):
        detect_lanes(np.zeros((0, 0, 3), dtype=np.uint8))


def test_detect_lanes_accepts_a_single_channel_frame():
    detection = detect_lanes(np.zeros((HEIGHT, WIDTH), dtype=np.uint8))
    assert detection.overlay.shape == (HEIGHT, WIDTH)
    assert detection.detected is False


def test_parser_defaults():
    args = build_parser().parse_args(["clip.mp4"])
    assert args.video == "clip.mp4"
    assert args.output == DEFAULT_OUTPUT
    assert args.max_frames is None


def test_parser_accepts_output_and_max_frames():
    args = build_parser().parse_args(["clip.mp4", "--output", "out.mp4", "--max-frames", "5"])
    assert args.output == "out.mp4"
    assert args.max_frames == 5


def test_main_reports_an_unreadable_video(tmp_path, capsys):
    exit_code = main([str(tmp_path / "missing.mp4")])
    assert exit_code == 1
    assert "cannot open video" in capsys.readouterr().err


def test_main_writes_an_annotated_video(tmp_path, capsys):
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for index in range(3):
        writer.write(np.full((HEIGHT, WIDTH, 3), 20 + index * 10, dtype=np.uint8))
    writer.release()

    output = tmp_path / "annotated.mp4"
    assert main([str(source), "--output", str(output)]) == 0
    assert output.exists()
    assert output.stat().st_size > 0
    assert "Processed 3 frames" in capsys.readouterr().out

    capture = cv2.VideoCapture(str(output))
    written = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        written += 1
    capture.release()
    assert written == 3


def test_detector_finds_both_boundaries_in_a_synthetic_scene():
    scene = benchmark.Scene(
        lateral_offset_m=0.0,
        heading_deg=0.0,
        light_scale=1.0,
        light_offset=0.0,
        noise_sigma=2.0,
        dashed=False,
        occluded_side=None,
    )
    frame = benchmark.render_scene(np.random.default_rng(7), scene)
    detection = detect_lanes(frame)
    assert detection.detected

    left_slope, _ = benchmark.line_to_parameters(detection.left_line)
    right_slope, _ = benchmark.line_to_parameters(detection.right_line)
    assert benchmark.slope_to_lateral_offset(left_slope) == pytest.approx(-1.75, abs=0.15)
    assert benchmark.slope_to_lateral_offset(right_slope) == pytest.approx(1.75, abs=0.15)
