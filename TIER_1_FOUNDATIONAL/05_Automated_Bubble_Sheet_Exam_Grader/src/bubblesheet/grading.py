"""Answer-key parsing and score computation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from . import template
from .scoring import QuestionResult, STATUS_ANSWERED


class KeyMismatchError(ValueError):
    """Raised when the answer key does not cover exactly the sheet's questions."""


@dataclass
class GradeReport:
    """Outcome of comparing a scored sheet with an answer key."""

    key: List[str]
    correct: int
    total: int
    percent: float
    review_questions: List[int] = field(default_factory=list)
    blank_questions: List[int] = field(default_factory=list)
    incorrect_questions: List[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "correct": self.correct,
            "total": self.total,
            "percent": round(self.percent, 2),
            "review_questions": self.review_questions,
            "blank_questions": self.blank_questions,
            "incorrect_questions": self.incorrect_questions,
        }


def parse_key(text: str, choices: int = template.N_CHOICES) -> List[str]:
    """Parse an answer key written as a letter string or as numbered lines.

    Accepted forms: ``"ABCDA..."``, ``"A B C D A"``, and numbered lines such as
    ``"1 A"`` or ``"1. A"``.
    """
    stripped = text.strip()
    if not stripped:
        raise ValueError("Answer key is empty.")

    allowed = set(template.CHOICE_LETTERS[:choices])
    numbered = re.findall(r"^\s*(\d+)\s*[\.\)\-:]?\s*([A-Za-z])\s*$", stripped, flags=re.MULTILINE)
    if numbered and len(numbered) >= 2:
        letters = [letter.upper() for _, letter in numbered]
    else:
        compact = re.sub(r"[\s,;|]+", "", stripped)
        if not compact.isalpha():
            raise ValueError("Answer key must contain only choice letters or numbered lines.")
        letters = list(compact.upper())

    invalid = [letter for letter in letters if letter not in allowed]
    if invalid:
        raise ValueError(f"Answer key contains invalid choices: {sorted(set(invalid))}")
    return letters


def load_key(path, choices: int = template.N_CHOICES) -> List[str]:
    return parse_key(Path(path).read_text(encoding="utf-8"), choices=choices)


def compare_answers(
    questions: Sequence[QuestionResult],
    key: Sequence[str],
) -> GradeReport:
    """Compare scored questions with the key; a length mismatch is an error."""
    key = [str(item).upper() for item in key]
    if len(key) != len(questions):
        raise KeyMismatchError(
            f"Answer key has {len(key)} answers but the sheet has {len(questions)} questions."
        )

    correct = 0
    review: List[int] = []
    blank: List[int] = []
    incorrect: List[int] = []
    for result, expected in zip(questions, key):
        if result.needs_review:
            review.append(result.question + 1)
            continue
        if result.status != STATUS_ANSWERED:
            blank.append(result.question + 1)
            continue
        if result.answer == expected:
            correct += 1
        else:
            incorrect.append(result.question + 1)

    total = len(key)
    percent = 100.0 * correct / total if total else 0.0
    return GradeReport(
        key=key,
        correct=correct,
        total=total,
        percent=percent,
        review_questions=review,
        blank_questions=blank,
        incorrect_questions=incorrect,
    )
