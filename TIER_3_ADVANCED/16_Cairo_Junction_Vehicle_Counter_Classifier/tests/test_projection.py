"""Tests for projected crossings and end-of-stream finalisation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vehicle_counter.counter import LineCrossingCounter  # noqa: E402


class FakeTrack:
    """Minimal stand-in for :class:`vehicle_counter.tracker.Track`."""

    def __init__(self, track_id, bbox, velocity, hits=5):
        self.track_id = track_id
        self.bbox = bbox
        self.velocity = velocity
        self.hits = hits
        self.meta = {"line": {"zone": None, "counted": False}}

    @property
    def centroid(self):
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


def test_track_stopping_short_of_line_is_counted_by_projection():
    counter = LineCrossingCounter(line_y=100.0, direction="up", extrapolate_frames=10)
    # Centroid at y=118, moving up 4 px per frame: the band edge (100 - 4) is
    # five frames away, inside the projection window.
    track = FakeTrack(1, (10.0, 100.0, 20.0, 36.0), (0.0, -4.0))
    events = counter.update([], frame_index=20, timestamp=2.0, retired=[(track, 20)])
    assert len(events) == 1
    event = events[0]
    assert event.extrapolated is True
    assert event.frame_index > 20
    assert event.direction == "up"


def test_slow_track_is_not_projected():
    counter = LineCrossingCounter(
        line_y=100.0, direction="up", extrapolate_frames=10, extrapolate_min_speed=2.0
    )
    track = FakeTrack(2, (10.0, 100.0, 20.0, 36.0), (0.0, -1.0))
    events = counter.update([], frame_index=20, timestamp=2.0, retired=[(track, 20)])
    assert events == []


def test_projection_is_bounded_by_the_window():
    counter = LineCrossingCounter(line_y=100.0, direction="up", extrapolate_frames=3)
    # 100 px below the band at 1.8 px per frame: 55 frames away, far outside.
    track = FakeTrack(3, (10.0, 170.0, 20.0, 36.0), (0.0, -1.8))
    events = counter.update([], frame_index=20, timestamp=2.0, retired=[(track, 20)])
    assert events == []


def test_finalize_counts_tracks_still_approaching_at_stream_end():
    counter = LineCrossingCounter(line_y=100.0, direction="up", extrapolate_frames=10)
    track = FakeTrack(4, (10.0, 100.0, 20.0, 36.0), (0.0, -5.0))
    events = counter.finalize([track], frame_index=44, timestamp=4.4)
    assert len(events) == 1
    assert events[0].extrapolated is True


def test_projection_happens_once_per_track():
    counter = LineCrossingCounter(line_y=100.0, direction="up", extrapolate_frames=10)
    track = FakeTrack(5, (10.0, 100.0, 20.0, 36.0), (0.0, -4.0))
    counter.update([], frame_index=20, timestamp=2.0, retired=[(track, 20)])
    counter.update([], frame_index=21, timestamp=2.1, retired=[(track, 20)])
    counter.finalize([track], frame_index=22, timestamp=2.2)
    assert counter.total == 1


def test_direction_filter_applies_to_projection():
    counter = LineCrossingCounter(line_y=100.0, direction="down", extrapolate_frames=10)
    track = FakeTrack(6, (10.0, 100.0, 20.0, 36.0), (0.0, -4.0))
    events = counter.update([], frame_index=20, timestamp=2.0, retired=[(track, 20)])
    assert events == []
