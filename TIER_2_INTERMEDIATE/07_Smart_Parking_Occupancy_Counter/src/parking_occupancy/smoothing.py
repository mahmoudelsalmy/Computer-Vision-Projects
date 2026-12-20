"""Temporal smoothing of per-bay occupancy decisions.

A single frame can lie: a passing car, a moving shadow, a wet patch or a
vehicle that another vehicle partly occludes all produce one-frame score
spikes. The smoother combines a rolling majority vote with a margin-based
fast path, so a bay needs several frames to change on ambiguous evidence but
still follows a clear change immediately:

* ``|margin| < hysteresis``: the frame is too close to the threshold to count,
  and the bay keeps its state;
* ``hysteresis <= |margin| < strong_margin``: ambiguous, so the state changes
  only when ``min_votes`` of the last ``window`` raw decisions agree;
* ``|margin| >= strong_margin``: the frame is decisive, so the state follows it
  at once instead of waiting for the window to fill.

The margins are in units of the calibration score standard deviation (see
:class:`~parking_occupancy.classify.ThresholdClassifier`), which makes the
settings portable between cameras.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .classify import ThresholdClassifier


@dataclass(frozen=True)
class BayState:
    """Smoothed and raw state of one bay after one frame."""

    bay_id: str
    score: float
    raw_occupied: bool
    smoothed_occupied: bool
    votes_occupied: int
    votes_total: int
    changed: bool


class HysteresisVoteSmoother:
    """Rolling vote over raw decisions plus a decisive-margin fast path."""

    def __init__(self, classifier: ThresholdClassifier, window: int = 5,
                 min_votes: int = 3, hysteresis: float = 0.1,
                 strong_margin: float = 1.0) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not 1 <= min_votes <= window:
            raise ValueError(f"min_votes must be between 1 and window={window}, got {min_votes}")
        if hysteresis < 0:
            raise ValueError(f"hysteresis must be >= 0, got {hysteresis}")
        if strong_margin <= hysteresis:
            raise ValueError(
                f"strong_margin ({strong_margin}) must be greater than hysteresis ({hysteresis})")
        self.classifier = classifier
        self.window = int(window)
        self.min_votes = int(min_votes)
        self.hysteresis = float(hysteresis)
        self.strong_margin = float(strong_margin)
        self._history: dict[str, deque[bool]] = {}
        self._state: dict[str, bool] = {}

    def state(self, bay_id: str) -> bool:
        return self._state.get(bay_id, False)

    def reset(self) -> None:
        self._history.clear()
        self._state.clear()

    def update(self, bay_id: str, score: float) -> BayState:
        raw = self.classifier.decide(score)
        history = self._history.setdefault(bay_id, deque(maxlen=self.window))
        history.append(raw)
        votes = sum(history)
        total = len(history)
        margin = self.classifier.margin(score)
        current = self._state.get(bay_id, False)

        if raw != current:
            if abs(margin) >= self.strong_margin:
                current = raw
            elif abs(margin) >= self.hysteresis:
                agreeing = votes if raw else total - votes
                if agreeing >= self.min_votes:
                    current = raw

        changed = current != self._state.get(bay_id, False)
        self._state[bay_id] = current
        return BayState(
            bay_id=bay_id,
            score=float(score),
            raw_occupied=raw,
            smoothed_occupied=current,
            votes_occupied=int(votes),
            votes_total=total,
            changed=changed,
        )
