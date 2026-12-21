"""Frame-to-video aggregation.

A video is scored by aggregating per-frame probabilities. Two aggregators are
provided:

``mean``
    Average the frame probabilities and threshold the average. This is the
    primary aggregator because it keeps confidence information.

``majority``
    Threshold every frame, then take the majority of the hard votes. An exact
    tie (possible when a video contributes an even number of frames) is
    reported as inconclusive rather than being broken in favour of the
    manipulated class: the tool must not accuse on a coin flip.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

DEFAULT_THRESHOLD = 0.5


def mean_vote(probabilities: Sequence[float], threshold: float = DEFAULT_THRESHOLD) -> Optional[int]:
    """Return 1 if the mean probability is at or above ``threshold``, else 0."""
    if len(probabilities) == 0:
        return None
    return int(float(np.mean(probabilities)) >= float(threshold))


def majority_vote(
    probabilities: Sequence[float], threshold: float = DEFAULT_THRESHOLD
) -> Optional[int]:
    """Return the majority hard vote, or ``None`` on an exact tie."""
    if len(probabilities) == 0:
        return None
    votes = [1 if float(p) >= float(threshold) else 0 for p in probabilities]
    fake = int(sum(votes))
    real = len(votes) - fake
    if fake > real:
        return 1
    if real > fake:
        return 0
    return None


def aggregate_video(
    probabilities: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
    method: str = "mean",
) -> Dict[str, object]:
    """Aggregate frame probabilities into a single video-level decision.

    Returns a dictionary with the decision, the aggregated score, the vote
    counts and a status of ``ok``, ``inconclusive`` or ``no_faces``.
    """
    probabilities = [float(p) for p in probabilities]
    if len(probabilities) == 0:
        return {
            "label": None,
            "status": "no_faces",
            "method": method,
            "score": None,
            "n_frames": 0,
            "n_manipulated_votes": 0,
            "n_real_votes": 0,
            "agreement": None,
            "tie": False,
        }
    if method not in ("mean", "majority"):
        raise ValueError(f"Unknown aggregation method: {method}")

    score = float(np.mean(probabilities))
    votes = [1 if p >= float(threshold) else 0 for p in probabilities]
    fake = int(sum(votes))
    real = len(votes) - fake
    label = mean_vote(probabilities, threshold) if method == "mean" else majority_vote(
        probabilities, threshold
    )
    tie = method == "majority" and fake == real
    status = "inconclusive" if label is None else "ok"
    agreement = max(fake, real) / len(votes)
    return {
        "label": label,
        "status": status,
        "method": method,
        "score": score,
        "n_frames": len(votes),
        "n_manipulated_votes": fake,
        "n_real_votes": real,
        "agreement": float(agreement),
        "tie": bool(tie),
    }


def aggregate_many(
    per_video: Iterable[Sequence[float]],
    threshold: float = DEFAULT_THRESHOLD,
    method: str = "mean",
) -> List[Dict[str, object]]:
    return [aggregate_video(p, threshold=threshold, method=method) for p in per_video]
