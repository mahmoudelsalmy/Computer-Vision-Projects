"""The committed sample clip must run through the documented command."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import main as cli  # noqa: E402

SAMPLE = PROJECT_ROOT / "data" / "input" / "clip.mp4"


def test_sample_clip_is_committed_and_readable():
    assert SAMPLE.is_file(), "run scripts/make_sample_clip.py"
    capture = cv2.VideoCapture(str(SAMPLE))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) >= 30
    finally:
        capture.release()


def test_documented_command_processes_the_sample(tmp_path):
    output = tmp_path / "annotated.mp4"
    processed = cli.process_video(str(SAMPLE), str(output), max_frames=5, lanes_only=False)
    assert processed == 5
    assert output.is_file() and output.stat().st_size > 0
