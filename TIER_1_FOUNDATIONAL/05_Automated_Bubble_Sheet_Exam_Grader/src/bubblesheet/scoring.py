"""Bubble scoring: measure ink inside each bubble and decide the answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import template

DEFAULT_MIN_FILL = 0.30
DEFAULT_REVIEW_RATIO = 0.60
INNER_RATIO = 0.72

STATUS_ANSWERED = "answered"
STATUS_BLANK = "blank"
STATUS_MULTIPLE = "multiple"


@dataclass
class QuestionResult:
    """Decision for one question."""

    question: int
    answer: str
    status: str
    fills: List[float]

    @property
    def needs_review(self) -> bool:
        return self.status == STATUS_MULTIPLE


@dataclass
class SheetScore:
    """Per-question decisions for one sheet."""

    questions: List[QuestionResult]
    min_fill: float
    review_ratio: float


def _disk_mask(radius: float, inner_ratio: float = INNER_RATIO) -> np.ndarray:
    inner = max(2, int(round(radius * inner_ratio)))
    span = np.arange(-inner, inner + 1)
    yy, xx = np.meshgrid(span, span, indexing="ij")
    return (xx * xx + yy * yy) <= inner * inner


def measure_fills(
    binary: np.ndarray,
    cells: Sequence[Dict],
    inner_ratio: float = INNER_RATIO,
) -> Dict[Tuple[int, int], float]:
    """Return the fraction of dark pixels inside the core of each bubble."""
    masks: Dict[int, np.ndarray] = {}
    fills: Dict[Tuple[int, int], float] = {}
    height, width = binary.shape[:2]
    for cell in cells:
        cx, cy = cell["center"]
        radius = cell["radius"]
        key = int(round(radius))
        if key not in masks:
            masks[key] = _disk_mask(radius, inner_ratio)
        mask = masks[key]
        mask_h, mask_w = mask.shape
        x0 = int(round(cx)) - mask_w // 2
        y0 = int(round(cy)) - mask_h // 2
        if x0 < 0 or y0 < 0 or x0 + mask_w > width or y0 + mask_h > height:
            fills[(cell["question"], cell["choice"])] = 0.0
            continue
        region = binary[y0:y0 + mask_h, x0:x0 + mask_w]
        fills[(cell["question"], cell["choice"])] = float(np.count_nonzero(region[mask])) / float(mask.sum())
    return fills


def decide_question(
    question: int,
    values: Sequence[float],
    min_fill: float = DEFAULT_MIN_FILL,
    review_ratio: float = DEFAULT_REVIEW_RATIO,
) -> QuestionResult:
    """Turn per-choice fill ratios into an answer, a blank or a review flag."""
    values = list(values)
    order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
    best = order[0]
    second = order[1] if len(order) > 1 else None

    if values[best] < min_fill:
        return QuestionResult(question, "", STATUS_BLANK, values)

    if (
        second is not None
        and values[second] >= min_fill
        and values[second] >= review_ratio * values[best]
    ):
        return QuestionResult(question, "", STATUS_MULTIPLE, values)

    letter = template.CHOICE_LETTERS[best] if best < len(template.CHOICE_LETTERS) else str(best)
    return QuestionResult(question, letter, STATUS_ANSWERED, values)


def score_sheet(
    binary: np.ndarray,
    cells: Sequence[Dict],
    questions: int = template.N_QUESTIONS,
    choices: int = template.N_CHOICES,
    min_fill: float = DEFAULT_MIN_FILL,
    review_ratio: float = DEFAULT_REVIEW_RATIO,
) -> SheetScore:
    """Score every question of a rectified sheet."""
    fills = measure_fills(binary, cells)
    results: List[QuestionResult] = []
    for question in range(questions):
        values = [fills.get((question, choice), 0.0) for choice in range(choices)]
        results.append(decide_question(question, values, min_fill, review_ratio))
    return SheetScore(questions=results, min_fill=min_fill, review_ratio=review_ratio)
