"""Missing clips must name the command that fetches them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_counting  # noqa: E402


def test_missing_clips_name_the_fetch_command():
    clips = [{"file": "definitely_absent_clip_00.avi"}]
    with pytest.raises(SystemExit) as excinfo:
        evaluate_counting.require_clips(clips)
    message = str(excinfo.value)
    assert "scripts/fetch_bmd45.py" in message
    assert "definitely_absent_clip_00.avi" in message


def test_present_clips_pass(tmp_path, monkeypatch):
    present = tmp_path / "clip_00.avi"
    present.write_bytes(b"")
    monkeypatch.setattr(evaluate_counting, "CLIP_DIR", tmp_path)
    evaluate_counting.require_clips([{"file": "clip_00.avi"}])
