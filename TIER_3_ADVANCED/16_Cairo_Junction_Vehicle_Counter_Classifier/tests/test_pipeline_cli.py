"""End-to-end behaviour of the pipeline and the command line interface."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from conftest import PROJECT_ROOT, write_clip
from vehicle_counter.pipeline import PipelineConfig, VideoProcessor

MAIN = os.path.join(PROJECT_ROOT, "src", "main.py")


def run_cli(*args):
    return subprocess.run(
        [sys.executable, MAIN, *args],
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_missing_file_raises_file_not_found(tmp_path):
    processor = VideoProcessor(PipelineConfig(draw=False))
    with pytest.raises(FileNotFoundError):
        processor.process(str(tmp_path / "does_not_exist.avi"))


def test_unreadable_input_raises_io_error(tmp_path):
    broken = tmp_path / "broken.avi"
    broken.write_bytes(b"this is not a video")
    processor = VideoProcessor(PipelineConfig(draw=False))
    with pytest.raises(IOError):
        processor.process(str(broken))


def test_directory_input_is_rejected(tmp_path):
    processor = VideoProcessor(PipelineConfig(draw=False))
    with pytest.raises(IOError):
        processor.process(str(tmp_path))


def test_synthetic_vehicle_is_counted_once(vehicle_clip):
    config = PipelineConfig(line_fraction=0.70, direction="up", draw=False)
    summary = VideoProcessor(config).process(vehicle_clip)
    assert summary["frames_processed"] > 10
    assert summary["line_y"] == pytest.approx(168.0)
    assert summary["total_crossings"] == 1
    assert summary["by_direction"]["up"] == 1


def test_static_clip_counts_nothing(static_clip):
    config = PipelineConfig(line_fraction=0.70, direction="up", draw=False)
    summary = VideoProcessor(config).process(static_clip)
    assert summary["total_crossings"] == 0


def test_direction_filter_suppresses_the_crossing(vehicle_clip):
    config = PipelineConfig(line_fraction=0.70, direction="down", draw=False)
    summary = VideoProcessor(config).process(vehicle_clip)
    assert summary["total_crossings"] == 0


def test_skip_frames_is_applied(vehicle_clip):
    config = PipelineConfig(line_fraction=0.70, direction="up", draw=False, skip_frames=3)
    summary = VideoProcessor(config).process(vehicle_clip)
    assert summary["frames_read"] - summary["frames_processed"] == 3


def test_stills_are_written(vehicle_clip, tmp_path):
    out = tmp_path / "stills"
    config = PipelineConfig(line_fraction=0.70, direction="up", draw=True)
    summary = VideoProcessor(config).process(
        vehicle_clip, stills_dir=str(out), still_frames=[5, 10], crossing_stills=1
    )
    assert len(summary["stills"]) == 2
    assert all(os.path.exists(path) for path in summary["stills"])
    assert len(summary["crossing_stills"]) == 1
    assert os.path.exists(summary["crossing_stills"][0])


def test_cli_writes_json_summary(vehicle_clip, tmp_path):
    json_path = tmp_path / "summary.json"
    result = run_cli(
        vehicle_clip, "--no-video", "--direction", "up", "--json", str(json_path), "--quiet"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"
    summary = json.loads(json_path.read_text())
    assert summary["total_crossings"] == 1
    assert summary["direction"] == "up"


def test_cli_reports_a_missing_file(tmp_path):
    result = run_cli(str(tmp_path / "nope.avi"), "--no-video")
    assert result.returncode == 1
    assert "error" in result.stderr.lower()


def test_cli_rejects_unreadable_input(tmp_path):
    broken = tmp_path / "broken.avi"
    broken.write_bytes(b"not a video")
    result = run_cli(str(broken), "--no-video")
    assert result.returncode == 1
    assert "error" in result.stderr.lower()


def test_cli_annotated_video_is_written(vehicle_clip, tmp_path):
    output = tmp_path / "annotated.avi"
    result = run_cli(vehicle_clip, "-o", str(output), "--direction", "up", "--quiet")
    assert result.returncode == 0, result.stderr
    assert output.exists() and output.stat().st_size > 0
