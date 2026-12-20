"""Frame-to-video aggregation logic."""

from __future__ import annotations

import pytest

from src.aggregate import aggregate_video, majority_vote, mean_vote


def test_mean_vote_threshold():
    assert mean_vote([0.9, 0.8, 0.7]) == 1
    assert mean_vote([0.1, 0.2, 0.3]) == 0
    assert mean_vote([0.5]) == 1


def test_majority_vote_basic():
    assert majority_vote([0.9, 0.8, 0.1]) == 1
    assert majority_vote([0.1, 0.2, 0.9]) == 0


def test_majority_vote_tie_is_inconclusive():
    assert majority_vote([0.9, 0.1]) is None
    assert majority_vote([0.9, 0.8, 0.1, 0.2]) is None


def test_aggregate_reports_tie_as_inconclusive():
    result = aggregate_video([0.9, 0.1], method="majority")
    assert result["label"] is None
    assert result["status"] == "inconclusive"
    assert result["tie"] is True
    assert result["n_manipulated_votes"] == 1
    assert result["n_real_votes"] == 1


def test_aggregate_mean_breaks_tie_by_score():
    result = aggregate_video([0.9, 0.1], method="mean")
    assert result["status"] == "ok"
    assert result["label"] == 1
    assert result["score"] == pytest.approx(0.5)


def test_aggregate_empty_is_no_faces():
    result = aggregate_video([])
    assert result["status"] == "no_faces"
    assert result["label"] is None
    assert result["n_frames"] == 0


def test_aggregate_unanimous_agreement():
    result = aggregate_video([0.99, 0.98, 0.97])
    assert result["agreement"] == 1.0
    assert result["n_frames"] == 3


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate_video([0.4, 0.6], method="median")
