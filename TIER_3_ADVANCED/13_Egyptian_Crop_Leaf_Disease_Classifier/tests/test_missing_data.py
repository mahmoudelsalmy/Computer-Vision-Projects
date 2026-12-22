"""A missing dataset must name the command that fetches it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from src.main import load_records  # noqa: E402


def test_missing_manifest_names_the_fetch_command(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        load_records(str(tmp_path / "absent"))
    message = str(excinfo.value)
    assert "python -m src.fetch_data" in message
    assert "split_manifest.csv" in message
