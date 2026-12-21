"""Multi-object tracking by IoU cost matching.

Each frame the detector reports a set of unordered boxes. The tracker keeps a
list of live tracks and solves a rectangular assignment problem between
predicted track boxes and detections, minimising ``1 - IoU``. The assignment is
solved optimally with the Hungarian algorithm (``scipy.optimize``).

Consequences that matter for counting:

* Every vehicle that is detected in consecutive frames keeps one identity, so a
  vehicle that crosses the counting line is one track, not N centroids.
* A track is only *confirmed* after ``min_hits`` hits, so single-frame noise
  never produces a crossing.
* A track that is not matched keeps coasting on its last velocity for up to
  ``max_missed`` frames. If the vehicle reappears within that window it is
  re-associated with the same identity, so a brief occlusion does not split it
  into two vehicles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # scipy is the documented dependency; fall back to a greedy matcher.
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except Exception:  # pragma: no cover - exercised only without scipy
    _linear_sum_assignment = None

Box = Tuple[float, float, float, float]


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union of two ``(x, y, w, h)`` boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_w = min(ax2, bx2) - max(ax, bx)
    inter_h = min(ay2, by2) - max(ay, by)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def normalized_center_distance(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Centre distance between two boxes in units of their mean diagonal."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    mean_diagonal = 0.5 * (np.hypot(aw, ah) + np.hypot(bw, bh))
    return float(np.hypot(acx - bcx, acy - bcy) / max(mean_diagonal, 1e-6))


def association_cost(box_a: Sequence[float], box_b: Sequence[float], distance_weight: float = 0.5) -> float:
    """Combined cost in ``[0, 1]``: IoU overlap plus normalised centre distance.

    Pure IoU is too strict for small, fast objects: a 14x10 pixel car moving
    five pixels per frame already loses most of its overlap, so a plain IoU gate
    fragments one vehicle into many tracks. Mixing in the centre distance keeps
    the association stable while still preferring overlapping boxes.
    """
    overlap_term = 1.0 - iou(box_a, box_b)
    distance_term = min(normalized_center_distance(box_a, box_b), 2.0) / 2.0
    return float((1.0 - distance_weight) * overlap_term + distance_weight * distance_term)


@dataclass
class TrackerConfig:
    """Association and lifetime parameters."""

    #: Weight of the centre-distance term in :func:`association_cost`.
    distance_weight: float = 0.85
    #: Maximum association cost accepted as a match.
    max_cost: float = 0.7
    #: Hits needed before a track is reported as a vehicle.
    min_hits: int = 2
    #: Frames a track survives without a matching detection.
    max_missed: int = 20
    #: Weight of the previous velocity when updating it (0 disables smoothing).
    velocity_smoothing: float = 0.4
    #: Use constant-velocity prediction when matching and coasting.
    use_velocity: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.distance_weight <= 1.0:
            raise ValueError("distance_weight must be within [0, 1]")
        if not 0.0 < self.max_cost <= 1.0:
            raise ValueError("max_cost must be within (0, 1]")
        if self.min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        if self.max_missed < 0:
            raise ValueError("max_missed must be non-negative")


@dataclass
class Track:
    """A single tracked vehicle."""

    track_id: int
    bbox: Box
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)
    confirmed: bool = False
    first_frame: int = 0
    last_frame: int = 0
    #: ``(frame_index, centroid_x, centroid_y, bbox)`` samples, most recent last.
    history: List[Tuple[int, float, float, Box]] = field(default_factory=list)
    #: Free-form slot used by the counter and the classifier.
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def centroid(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)

    @property
    def area(self) -> float:
        return self.bbox[2] * self.bbox[3]

    def predict(self) -> Box:
        """Constant-velocity prediction of the box at the next frame."""
        x, y, w, h = self.bbox
        vx, vy = self.velocity
        return (x + vx, y + vy, w, h)

    def predicted_centroid(self) -> Tuple[float, float]:
        x, y, w, h = self.predict()
        return (x + w / 2.0, y + h / 2.0)


class Tracker:
    """IoU/Hungarian tracker with confirmation and coasting."""

    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        self.config = config or TrackerConfig()
        self.tracks: List[Track] = []
        self._next_id = 1
        #: Frame size used to retire tracks that have left the image.
        self.frame_size: Optional[Tuple[int, int]] = None
        #: ``(track, frame_index)`` of tracks retired recently, most recent last.
        #: The counter uses it to stitch a fragment that reappears above the
        #: counting line to the track that vanished below it.
        self.recently_retired: List[Tuple[Track, int]] = []
        #: Frames a retired track stays available for stitching.
        self.retired_memory: int = 15

    def set_frame_size(self, width: int, height: int) -> None:
        """Tell the tracker the image size so off-screen tracks can be retired.

        A track that coasts with constant velocity leaves the image within a
        few frames on this footage. Without this check it keeps predicting a
        box far outside the frame for ``max_missed`` frames, and those ghost
        tracks compete for detections and can be counted as crossings.
        """
        self.frame_size = (int(width), int(height))

    def _outside_frame(self, track: Track) -> bool:
        if self.frame_size is None:
            return False
        width, height = self.frame_size
        x, y, w, h = track.bbox
        return x + w < 0 or y + h < 0 or x > width or y > height

    # -- helpers ------------------------------------------------------------
    def _assign(self, cost: np.ndarray) -> List[Tuple[int, int]]:
        if cost.size == 0:
            return []
        if _linear_sum_assignment is not None:
            rows, cols = _linear_sum_assignment(cost)
            return list(zip(rows.tolist(), cols.tolist()))
        # Greedy fallback: cheapest pairs first.
        pairs: List[Tuple[int, int]] = []
        used_r, used_c = set(), set()
        for flat in np.argsort(cost, axis=None):
            r, c = divmod(int(flat), cost.shape[1])
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c))
        return pairs

    def _new_track(self, bbox: Box, frame_index: int) -> Track:
        track = Track(track_id=self._next_id, bbox=tuple(float(v) for v in bbox))
        self._next_id += 1
        track.first_frame = frame_index
        track.last_frame = frame_index
        cx, cy = track.centroid
        track.history.append((frame_index, cx, cy, track.bbox))
        return track

    # -- main step ----------------------------------------------------------
    def update(self, detections: Sequence[object], frame_index: int = 0) -> List[Track]:
        """Advance one frame and return every live track.

        ``detections`` may be :class:`~vehicle_counter.detector.Detection`
        instances or any object exposing ``bbox``.
        """
        boxes: List[Box] = []
        for det in detections:
            bbox = getattr(det, "bbox", None)
            if bbox is None:
                bbox = det  # allow raw (x, y, w, h) tuples
            boxes.append(tuple(float(v) for v in bbox))

        predictions = [t.predict() if self.config.use_velocity else t.bbox for t in self.tracks]

        matches: Dict[int, int] = {}
        if self.tracks and boxes:
            cost = np.empty((len(self.tracks), len(boxes)), dtype=np.float64)
            for ti, pred in enumerate(predictions):
                for di, box in enumerate(boxes):
                    cost[ti, di] = association_cost(pred, box, self.config.distance_weight)
            for ti, di in self._assign(cost):
                if cost[ti, di] <= self.config.max_cost:
                    matches[ti] = di

        survivors: List[Track] = []
        dropped: List[Track] = []
        for ti, track in enumerate(self.tracks):
            track.age += 1
            if ti in matches:
                new_box = boxes[matches[ti]]
                old_cx, old_cy = track.centroid
                track.bbox = new_box
                cx, cy = track.centroid
                if self.config.use_velocity:
                    alpha = self.config.velocity_smoothing
                    track.velocity = (
                        alpha * track.velocity[0] + (1 - alpha) * (cx - old_cx),
                        alpha * track.velocity[1] + (1 - alpha) * (cy - old_cy),
                    )
                track.hits += 1
                track.time_since_update = 0
                track.last_frame = frame_index
                track.history.append((frame_index, cx, cy, new_box))
                if len(track.history) > 200:
                    del track.history[:-200]
                track.confirmed = track.hits >= self.config.min_hits
                survivors.append(track)
                continue

            # No detection this frame: coast on the predicted box, or drop it.
            track.time_since_update += 1
            if self.config.use_velocity:
                track.bbox = track.predict()
            if track.time_since_update <= self.config.max_missed:
                survivors.append(track)
            else:
                dropped.append(track)

        matched_detections = set(matches.values())
        for di, box in enumerate(boxes):
            if di in matched_detections:
                continue
            survivors.append(self._new_track(box, frame_index))

        kept: List[Track] = []
        for track in survivors:
            if self._outside_frame(track):
                dropped.append(track)
            else:
                kept.append(track)
        self.tracks = kept
        if dropped:
            self.recently_retired.extend((track, frame_index) for track in dropped)
        if self.recently_retired:
            horizon = frame_index - self.retired_memory
            self.recently_retired = [
                (track, seen) for track, seen in self.recently_retired if seen >= horizon
            ]
        return list(self.tracks)

    # -- reporting ----------------------------------------------------------
    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.confirmed and t.time_since_update == 0]

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
