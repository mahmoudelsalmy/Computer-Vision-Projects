"""The dev/test threshold protocol: selection rules and report shape."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from tune_vehicle_threshold import select_threshold  # noqa: E402


def test_selects_the_best_f1():
    rows = [
        {"threshold": 0.25, "f1": 0.50},
        {"threshold": 0.35, "f1": 0.58},
        {"threshold": 0.45, "f1": 0.55},
    ]
    assert select_threshold(rows)["threshold"] == 0.35


def test_ties_go_to_the_higher_threshold():
    """A tie must not be broken toward the noisier operating point."""
    rows = [
        {"threshold": 0.35, "f1": 0.55},
        {"threshold": 0.45, "f1": 0.55},
    ]
    assert select_threshold(rows)["threshold"] == 0.45


def test_empty_sweep_is_rejected():
    with pytest.raises(ValueError):
        select_threshold([])
