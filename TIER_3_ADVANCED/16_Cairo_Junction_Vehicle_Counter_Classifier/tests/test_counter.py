"""Line-crossing logic: one count per track, direction handling, gaps."""
from __future__ import annotations

import pytest

from vehicle_counter.counter import LineCrossingCounter

LINE = 100.0


class FakeTrack:
    """Minimal stand-in for a tracker track."""

    def __init__(self, track_id: int, cy: float, height: float = 20.0, cx: float = 100.0):
        self.track_id = track_id
        self.bbox = (cx - 17.0, cy - height / 2.0, 34.0, height)
        self.meta = {}

    @property
    def centroid(self):
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


def move(track, cy):
    """Move an existing track to a new centroid height, keeping its identity."""
    track.bbox = (track.bbox[0], cy - track.bbox[3] / 2.0, track.bbox[2], track.bbox[3])
    return track


def test_vehicle_crossing_is_counted_exactly_once():
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(1, 140)
    events = []
    for frame, cy in enumerate((140, 132, 124, 116, 108, 100, 92, 84, 76)):
        events.extend(counter.update([move(track, cy)], frame_index=frame))
    assert len(events) == 1, "one vehicle produces one crossing"
    assert counter.total == 1
    assert counter.counts_by_direction()["up"] == 1


def test_repeated_crossings_of_one_track_are_counted_once():
    """A track that wobbles back over the line must not be counted twice."""
    counter = LineCrossingCounter(LINE, direction="both")
    track = FakeTrack(7, 140)
    sequence = (140, 120, 96, 80, 96, 120, 140, 120, 96, 80)
    for frame, cy in enumerate(sequence):
        counter.update([move(track, cy)], frame_index=frame)
    assert counter.total == 1


def test_noise_inside_the_band_does_not_count():
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(3, 104)
    for frame, cy in enumerate((103, 98, 102, 99, 101, 100)):
        counter.update([move(track, cy)], frame_index=frame)
    assert counter.total == 0, "jitter inside the dead band must not count"


def test_wrong_direction_is_not_counted():
    counter = LineCrossingCounter(LINE, direction="down")
    track = FakeTrack(5, 140)
    for frame, cy in enumerate((140, 124, 108, 92, 76)):
        counter.update([move(track, cy)], frame_index=frame)
    assert counter.total == 0
    assert counter.events == []


def test_track_that_starts_past_the_line_is_not_counted():
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(9, 60)
    for frame, cy in enumerate((60, 54, 48, 42)):
        counter.update([move(track, cy)], frame_index=frame)
    assert counter.total == 0, "a track first seen above the line has no previous side"


def test_vehicle_lost_and_reacquired_is_counted_once():
    """The track disappears below the line and reappears above it."""
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(11, 140)
    counter.update([move(track, 140)], frame_index=0)
    counter.update([move(track, 132)], frame_index=1)

    # The tracker coasts the track for several frames: no detections, so the
    # counter is called without it, then the same track comes back above.
    for frame in range(2, 5):
        counter.update([], frame_index=frame)
    for frame, cy in enumerate((88, 80, 72), start=5):
        counter.update([move(track, cy)], frame_index=frame)

    assert counter.total == 1, "vanish and return must count once, not twice"


def test_two_vehicles_crossing_together_are_both_counted():
    counter = LineCrossingCounter(LINE, direction="up")
    left, right = FakeTrack(21, 140, cx=60), FakeTrack(22, 140, cx=240)
    for frame, cy in enumerate((140, 120, 96, 76)):
        counter.update([move(left, cy), move(right, cy)], frame_index=frame)
    assert counter.total == 2
    assert {event.track_id for event in counter.events} == {21, 22}


def test_event_carries_frame_time_and_position():
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(4, 140)
    for frame, cy in enumerate((140, 120, 96, 76)):
        new = counter.update([move(track, cy)], frame_index=frame, timestamp=frame / 10.0)
        if new:
            event = new[0]
            assert event.frame_index == frame
            assert event.timestamp == pytest.approx(frame / 10.0)
            assert event.centroid[1] < LINE
            assert event.direction == "up"


def test_reset_clears_events():
    counter = LineCrossingCounter(LINE, direction="up")
    track = FakeTrack(1, 140)
    for frame, cy in enumerate((140, 120, 96, 76)):
        counter.update([move(track, cy)], frame_index=frame)
    assert counter.total == 1
    counter.reset()
    assert counter.total == 0 and counter.counted_ids() == set()


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        LineCrossingCounter(LINE, direction="sideways")
    with pytest.raises(ValueError):
        LineCrossingCounter(-1.0, direction="up")
