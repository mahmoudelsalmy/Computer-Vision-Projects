"""Tests for the temporal smoother."""

import pytest

from parking_occupancy.classify import ThresholdClassifier
from parking_occupancy.smoothing import HysteresisVoteSmoother

CLASSIFIER = ThresholdClassifier(threshold=0.5, polarity=">", scale=0.7)


def feed(smoother, bay_id, scores):
    return [smoother.update(bay_id, score) for score in scores]


def test_single_ambiguous_frame_does_not_flip_an_occupied_bay():
    smoother = HysteresisVoteSmoother(CLASSIFIER, window=5, min_votes=3,
                                      hysteresis=0.1, strong_margin=0.5)
    states = feed(smoother, "bay_1", [0.9, 0.9, 0.9, 0.2, 0.9, 0.9])
    assert [state.smoothed_occupied for state in states] == [True] * 6


def test_sequence_of_ambiguous_frames_does_flip_the_bay():
    smoother = HysteresisVoteSmoother(CLASSIFIER, window=5, min_votes=3,
                                      hysteresis=0.1, strong_margin=0.5)
    states = feed(smoother, "bay_1", [0.9, 0.9, 0.9, 0.2, 0.2, 0.2])
    assert [state.smoothed_occupied for state in states] == [True, True, True, True, True, False]


def test_decisive_frame_switches_state_without_waiting_for_votes():
    smoother = HysteresisVoteSmoother(CLASSIFIER, window=5, min_votes=3,
                                      hysteresis=0.1, strong_margin=0.5)
    feed(smoother, "bay_1", [0.9, 0.9, 0.9])
    state = smoother.update("bay_1", -0.5)  # margin -1.43, decisive
    assert state.smoothed_occupied is False
    assert state.changed is True


def test_bays_are_tracked_independently():
    smoother = HysteresisVoteSmoother(CLASSIFIER, window=3, min_votes=2,
                                      hysteresis=0.1, strong_margin=0.5)
    feed(smoother, "bay_1", [0.9, 0.9])
    feed(smoother, "bay_2", [0.1, 0.1])
    assert smoother.state("bay_1") is True
    assert smoother.state("bay_2") is False


def test_vote_counts_are_reported():
    smoother = HysteresisVoteSmoother(CLASSIFIER, window=5, min_votes=3,
                                      hysteresis=0.1, strong_margin=0.5)
    state = feed(smoother, "bay_1", [0.9, 0.2, 0.9])[-1]
    assert state.votes_total == 3
    assert state.votes_occupied == 2


def test_reset_forgets_every_bay():
    smoother = HysteresisVoteSmoother(CLASSIFIER)
    feed(smoother, "bay_1", [0.9, 0.9, 0.9])
    smoother.reset()
    assert smoother.state("bay_1") is False


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="min_votes"):
        HysteresisVoteSmoother(CLASSIFIER, window=3, min_votes=4)
    with pytest.raises(ValueError, match="window"):
        HysteresisVoteSmoother(CLASSIFIER, window=0, min_votes=1)
    with pytest.raises(ValueError, match="strong_margin"):
        HysteresisVoteSmoother(CLASSIFIER, hysteresis=0.5, strong_margin=0.5)
