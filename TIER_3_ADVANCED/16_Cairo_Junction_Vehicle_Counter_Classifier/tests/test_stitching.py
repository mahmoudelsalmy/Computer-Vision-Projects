"""Fragment stitching: a vehicle lost at the line and re-acquired above it."""
from __future__ import annotations

from vehicle_counter.counter import LineCrossingCounter

from test_counter import LINE, FakeTrack, move


def test_fragment_reappearing_above_the_line_is_counted_once():
    counter = LineCrossingCounter(LINE, direction="up", stitch_window=5, stitch_distance=25.0)
    lost = FakeTrack(1, 140)  # last seen below the line
    retired = [(lost, 3)]
    fresh = FakeTrack(2, 60)  # reappears above the line
    events = counter.update([fresh], frame_index=6, retired=retired)
    assert len(events) == 1
    assert events[0].stitched is True
    assert counter.total == 1


def test_no_stitch_without_stitching_enabled():
    counter = LineCrossingCounter(LINE, direction="up")
    lost = FakeTrack(1, 140)
    fresh = FakeTrack(2, 60)
    assert counter.update([fresh], frame_index=6, retired=[(lost, 3)]) == []
    assert counter.total == 0


def test_no_stitch_when_the_lost_track_was_above_the_line():
    counter = LineCrossingCounter(LINE, direction="up", stitch_window=5)
    lost = FakeTrack(1, 40)  # already above: nothing to stitch to
    fresh = FakeTrack(2, 60)
    assert counter.update([fresh], frame_index=6, retired=[(lost, 3)]) == []
    assert counter.total == 0


def test_no_stitch_when_the_lost_track_is_too_old():
    counter = LineCrossingCounter(LINE, direction="up", stitch_window=5)
    lost = FakeTrack(1, 140)
    fresh = FakeTrack(2, 60)
    assert counter.update([fresh], frame_index=20, retired=[(lost, 3)]) == []
    assert counter.total == 0


def test_no_stitch_when_the_fragment_is_too_far_sideways():
    counter = LineCrossingCounter(LINE, direction="up", stitch_window=5, stitch_distance=25.0)
    lost = FakeTrack(1, 140, cx=40)
    fresh = FakeTrack(2, 60, cx=200)
    assert counter.update([fresh], frame_index=6, retired=[(lost, 3)]) == []
    assert counter.total == 0


def test_stitched_fragment_is_not_counted_twice():
    counter = LineCrossingCounter(LINE, direction="up", stitch_window=5)
    lost = FakeTrack(1, 140)
    retired = [(lost, 3)]
    fresh = FakeTrack(2, 60)
    counter.update([fresh], frame_index=6, retired=retired)
    for frame, cy in enumerate((50, 40, 30), start=7):
        counter.update([move(fresh, cy)], frame_index=frame, retired=retired)
    assert counter.total == 1
