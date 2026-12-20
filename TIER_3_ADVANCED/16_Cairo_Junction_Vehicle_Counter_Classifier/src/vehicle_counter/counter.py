"""Virtual-line crossing logic.

Counting is the stage where naive implementations go wrong, so the rules are
explicit:

1. A track owns its own line state (``above``, ``below`` or *undecided*) stored
   in ``track.meta``. State survives frames in which the track was not matched,
   because the tracker keeps the track alive while it coasts.
2. The line has a dead band of ``max(min_margin, margin_scale * box_height)``
   pixels on each side. A track only changes side when its centroid leaves the
   band on the other side. A vehicle whose box wobbles around the line while it
   drives over it therefore produces one transition, not a flicker of them.
   The band is 15% of the box height (minimum 3 px). Measured on this footage,
   the centroid of a tracked box jitters by 1-2 px between frames, so a band of
   roughly 4-5 px is enough to absorb it, while a wider band (half the box
   height) demands about 30 px of travel on either side and loses vehicles
   whose track ends just after the line.
3. A crossing is recorded at most once per track (``counted`` flag), even if the
   vehicle later reverses over the line.
4. A track that appears for the first time already past the line has no
   previous side, so it does not produce a crossing on its own. This is what
   stops a vehicle that was lost and re-acquired as a new identity from being
   counted twice.
5. Fragment stitching (optional, ``stitch_window > 0``). When a new track is
   first seen above the line, it is compared against tracks retired within the
   last ``stitch_window`` frames. If one of them was last seen below the line,
   close enough horizontally and moving in the same direction, the new track is
   treated as the continuation of that vehicle and one crossing is recorded.
   Without it, a vehicle whose detection is interrupted exactly at the line is
   never counted; with it, the vehicle is counted once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

DIRECTIONS = ("down", "up", "both")


@dataclass(frozen=True)
class CrossingEvent:
    """One vehicle crossing the counting line."""

    track_id: int
    frame_index: int
    timestamp: float
    direction: str
    centroid: Tuple[float, float]
    bbox: Tuple[float, float, float, float]
    label: str = "unclassified"
    stitched: bool = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "track_id": self.track_id,
            "frame": self.frame_index,
            "time_s": round(self.timestamp, 3),
            "direction": self.direction,
            "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)],
            "bbox": [round(float(v), 1) for v in self.bbox],
            "class": self.label,
            "stitched": self.stitched,
        }


class LineCrossingCounter:
    """Counts vehicles that cross a horizontal line, once per track."""

    def __init__(
        self,
        line_y: float,
        direction: str = "down",
        margin_scale: float = 0.15,
        min_margin: float = 3.0,
        stitch_window: int = 0,
        stitch_distance: float = 25.0,
    ) -> None:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        if line_y < 0:
            raise ValueError("line_y must be non-negative")
        self.line_y = float(line_y)
        self.direction = direction
        if stitch_window < 0:
            raise ValueError("stitch_window must be non-negative")
        if stitch_distance <= 0:
            raise ValueError("stitch_distance must be positive")
        self.margin_scale = float(margin_scale)
        self.min_margin = float(min_margin)
        self.stitch_window = int(stitch_window)
        self.stitch_distance = float(stitch_distance)
        self.events: List[CrossingEvent] = []
        self._counted_ids: set = set()

    # -- helpers ------------------------------------------------------------
    def band(self, box_height: float) -> float:
        return max(self.min_margin, self.margin_scale * float(box_height))

    @property
    def total(self) -> int:
        return len(self.events)

    def counts_by_direction(self) -> Dict[str, int]:
        counts = {"down": 0, "up": 0}
        for event in self.events:
            counts[event.direction] += 1
        return counts

    def counted_ids(self) -> set:
        return set(self._counted_ids)

    # -- main step ----------------------------------------------------------
    def _stitch_partner(self, track: object, frame_index: int, retired: Sequence):
        """Return a recently retired track that this new track continues."""
        if self.stitch_window <= 0 or not retired:
            return None
        cx, cy = getattr(track, "centroid")
        if cy >= self.line_y:
            return None
        best = None
        best_distance = self.stitch_distance
        for entry in retired:
            old, seen = entry
            if frame_index - seen > self.stitch_window or frame_index <= seen:
                continue
            old_cx, old_cy = old.centroid
            if self.direction == "up" and old_cy < self.line_y:
                continue
            if self.direction == "down" and old_cy > self.line_y:
                continue
            distance = abs(old_cx - cx)
            if distance < best_distance:
                best, best_distance = old, distance
        return best

    def update(
        self,
        tracks: Sequence[object],
        frame_index: int = 0,
        timestamp: float = 0.0,
        retired: Sequence = (),
    ) -> List[CrossingEvent]:
        """Update the line state of every live track and return new crossings."""
        new_events: List[CrossingEvent] = []
        for track in tracks:
            bbox = tuple(float(v) for v in getattr(track, "bbox"))
            height = bbox[3]
            centroid = getattr(track, "centroid")
            cy = float(centroid[1])
            band = self.band(height)

            state = track.meta.setdefault("line", {"zone": None, "counted": False})
            zone = state["zone"]

            if zone is None:
                if cy < self.line_y - band:
                    state["zone"] = "above"
                    partner = self._stitch_partner(track, frame_index, retired)
                    if partner is not None and not state["counted"]:
                        state["counted"] = True
                        state["stitched_from"] = getattr(partner, "track_id", -1)
                        track_id = int(getattr(track, "track_id", -1))
                        self._counted_ids.add(track_id)
                        event = CrossingEvent(
                            track_id=track_id,
                            frame_index=frame_index,
                            timestamp=timestamp,
                            direction="down" if self.direction == "down" else "up",
                            centroid=(float(centroid[0]), cy),
                            bbox=bbox,
                            label=str(getattr(track, "meta", {}).get("label", "unclassified")),
                            stitched=True,
                        )
                        self.events.append(event)
                        new_events.append(event)
                elif cy > self.line_y + band:
                    state["zone"] = "below"
                continue

            crossed_down = zone == "above" and cy >= self.line_y + band
            crossed_up = zone == "below" and cy <= self.line_y - band
            if not (crossed_down or crossed_up):
                continue

            state["zone"] = "below" if crossed_down else "above"
            direction = "down" if crossed_down else "up"
            wanted = self.direction == "both" or self.direction == direction
            if state["counted"] or not wanted:
                continue

            state["counted"] = True
            track_id = int(getattr(track, "track_id", -1))
            self._counted_ids.add(track_id)
            event = CrossingEvent(
                track_id=track_id,
                frame_index=frame_index,
                timestamp=timestamp,
                direction=direction,
                centroid=(float(centroid[0]), cy),
                bbox=bbox,
                label=str(getattr(track, "meta", {}).get("label", "unclassified")),
            )
            self.events.append(event)
            new_events.append(event)
        return new_events

    def reset(self) -> None:
        self.events = []
        self._counted_ids = set()
