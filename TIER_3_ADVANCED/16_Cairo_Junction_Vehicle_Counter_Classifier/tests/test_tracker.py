"""Track association, identity and lifetime."""
from __future__ import annotations

import pytest

from vehicle_counter.detector import Detection
from vehicle_counter.tracker import Tracker, TrackerConfig


def box_at(y: float, x: float = 140.0, w: float = 34.0, h: float = 24.0):
    return Detection(int(x), int(y), int(w), int(h), float(w * h), 1.0)


def test_identity_is_preserved_across_frames():
    tracker = Tracker()
    seen = set()
    for frame in range(6):
        tracks = tracker.update([box_at(200 - 6 * frame)], frame_index=frame)
        assert len(tracks) == 1
        seen.add(tracks[0].track_id)
    assert len(seen) == 1, "the same vehicle must keep one identity"
    track = tracker.tracks[0]
    assert track.hits == 6
    assert track.confirmed is True


def test_two_vehicles_get_distinct_identities():
    tracker = Tracker()
    for frame in range(5):
        tracks = tracker.update(
            [box_at(200 - 6 * frame, x=60), box_at(200 - 6 * frame, x=220)],
            frame_index=frame,
        )
        assert len(tracks) == 2
    ids = sorted(t.track_id for t in tracker.tracks)
    assert len(ids) == 2 and ids[0] != ids[1]


def test_track_keeps_identity_across_a_short_gap():
    """A vehicle hidden for a few frames must not come back as a new vehicle."""
    tracker = Tracker(TrackerConfig(max_missed=10))
    for frame in range(4):
        tracker.update([box_at(200 - 6 * frame)], frame_index=frame)
    original = tracker.tracks[0].track_id

    for frame in range(4, 7):  # no detection at all
        tracks = tracker.update([], frame_index=frame)
        assert len(tracks) == 1, "the track must coast through the gap"

    for frame in range(7, 11):
        tracks = tracker.update([box_at(200 - 6 * frame)], frame_index=frame)
    ids = {t.track_id for t in tracker.tracks}
    assert ids == {original}, "the reappearing vehicle must reuse its identity"


def test_track_is_retired_after_max_missed_frames():
    tracker = Tracker(TrackerConfig(max_missed=2))
    tracker.update([box_at(150)], frame_index=0)
    assert len(tracker.tracks) == 1
    tracker.update([], frame_index=1)
    tracker.update([], frame_index=2)
    assert len(tracker.tracks) == 1
    tracker.update([], frame_index=3)
    assert tracker.tracks == [], "a track must not live forever without detections"


def test_track_that_leaves_the_frame_is_retired():
    tracker = Tracker(TrackerConfig(max_missed=20))
    tracker.set_frame_size(320, 240)
    tracker.update([box_at(60)], frame_index=0)
    tracker.update([box_at(50)], frame_index=1)
    for frame in range(2, 20):
        tracker.update([], frame_index=frame)
    assert tracker.tracks == [], "a coasting track that left the image must be dropped"


def test_unmatched_detection_creates_a_new_track():
    tracker = Tracker()
    tracker.update([box_at(200, x=40)], frame_index=0)
    tracker.update([box_at(200, x=40)], frame_index=1)
    first = tracker.tracks[0].track_id
    tracker.update([box_at(200, x=40), box_at(120, x=250)], frame_index=2)
    ids = {t.track_id for t in tracker.tracks}
    assert len(ids) == 2 and first in ids


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        TrackerConfig(distance_weight=1.5)
    with pytest.raises(ValueError):
        TrackerConfig(max_cost=0.0)
    with pytest.raises(ValueError):
        TrackerConfig(min_hits=0)
