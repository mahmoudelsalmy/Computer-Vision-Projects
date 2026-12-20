"""End-to-end pipeline: image in, graded sheet out."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import detect, grading, grid, scoring, template


@dataclass
class SheetGrading:
    """Everything produced for one graded sheet."""

    detection: detect.SheetDetection
    grid: grid.GridResult
    questions: List[scoring.QuestionResult]
    rectified: np.ndarray
    binary: np.ndarray
    annotated: np.ndarray
    report: Optional[grading.GradeReport] = None
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def answers(self) -> List[str]:
        return [question.answer for question in self.questions]

    @property
    def review_questions(self) -> List[int]:
        return [question.question + 1 for question in self.questions if question.needs_review]


def annotate(
    rectified: np.ndarray,
    questions: Sequence[scoring.QuestionResult],
    report: Optional[grading.GradeReport] = None,
) -> np.ndarray:
    """Draw the scoring decision on the rectified sheet."""
    canvas = rectified.copy()
    scale = canvas.shape[1] / float(template.CANONICAL_WIDTH)
    thickness = max(2, int(round(2.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    geometry = template.layout(canvas.shape[1], canvas.shape[0])

    for result in questions:
        values = list(result.fills)
        best = int(np.argmax(values)) if values else 0
        chosen_correct = None
        if report is not None and result.status == scoring.STATUS_ANSWERED:
            chosen_correct = result.answer == report.key[result.question]

        if result.status == scoring.STATUS_MULTIPLE:
            colour = (0, 0, 230)
        elif result.status == scoring.STATUS_BLANK:
            colour = (0, 140, 255)
        elif chosen_correct is False:
            colour = (0, 0, 230)
        else:
            colour = (0, 150, 0)

        cell = next(
            cell
            for cell in geometry["cells"]
            if cell["question"] == result.question and cell["choice"] == best
        )
        centre = (int(round(cell["center"][0])), int(round(cell["center"][1])))
        radius = int(round(cell["radius"] * 1.55))
        cv2.circle(canvas, centre, radius, colour, thickness, cv2.LINE_AA)

        if result.status != scoring.STATUS_ANSWERED:
            row_y = int(round(cell["center"][1]))
            column = result.question // template.ROWS_PER_COLUMN
            left = int(round((template.COLUMN_X[column] - 0.045) * canvas.shape[1]))
            right = int(round((template.COLUMN_X[column] + 4 * template.CHOICE_PITCH + 0.030) * canvas.shape[1]))
            cv2.rectangle(
                canvas,
                (left, row_y - int(0.014 * canvas.shape[0])),
                (right, row_y + int(0.014 * canvas.shape[0])),
                colour,
                1,
                cv2.LINE_AA,
            )

    banner_height = int(0.035 * canvas.shape[0])
    banner = canvas[:banner_height].copy()
    canvas[:banner_height] = cv2.addWeighted(banner, 0.25, np.full_like(banner, 255), 0.75, 0)

    if report is not None:
        text = (
            f"Score {report.correct}/{report.total} ({report.percent:.1f}%)   "
            f"review {len(report.review_questions)}   blank {len(report.blank_questions)}"
        )
    else:
        review = sum(1 for question in questions if question.needs_review)
        blank = sum(1 for question in questions if question.status == scoring.STATUS_BLANK)
        text = f"review {review}   blank {blank}"
    cv2.putText(
        canvas,
        text,
        (int(0.02 * canvas.shape[1]), int(0.024 * canvas.shape[0])),
        font,
        0.7 * scale,
        (20, 20, 20),
        max(1, int(round(1.5 * scale))),
        cv2.LINE_AA,
    )
    return canvas


def grade_image(
    path,
    key: Optional[Sequence[str]] = None,
    manual_corners: Optional[Sequence[Sequence[float]]] = None,
    grid_override: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    min_fill: float = scoring.DEFAULT_MIN_FILL,
    review_ratio: float = scoring.DEFAULT_REVIEW_RATIO,
    refine_grid: bool = True,
    allow_outline_fallback: bool = True,
    make_overlay: bool = True,
) -> SheetGrading:
    """Detect, rectify, score and optionally grade one answer sheet image."""
    timings: Dict[str, float] = {}

    started = time.perf_counter()
    image = detect.load_image(path)
    timings["load"] = time.perf_counter() - started

    started = time.perf_counter()
    detection = detect.detect_sheet(
        image,
        manual_corners=manual_corners,
        allow_outline_fallback=allow_outline_fallback,
    )
    timings["detect"] = time.perf_counter() - started

    started = time.perf_counter()
    rectified = detect.rectify(image, detection.corners)
    timings["rectify"] = time.perf_counter() - started

    geometry = template.layout(rectified.shape[1], rectified.shape[0])
    gray = detect.to_gray(rectified)

    started = time.perf_counter()
    binary = grid.binarize(gray)
    if grid_override is not None:
        origin, cell_size = grid_override
        cells = grid.manual_grid_cells(geometry, origin, cell_size)
        grid_result = grid.GridResult(
            cells=cells,
            source="manual",
            matched_ratio=1.0,
            bubble_count=0,
            offset=(0.0, 0.0),
        )
    else:
        grid_result = grid.locate_grid(gray, geometry, refine=refine_grid)
    timings["grid"] = time.perf_counter() - started

    started = time.perf_counter()
    scored = scoring.score_sheet(
        binary,
        grid_result.cells,
        questions=geometry["questions"],
        choices=geometry["choices"],
        min_fill=min_fill,
        review_ratio=review_ratio,
    )
    timings["score"] = time.perf_counter() - started

    report = None
    if key is not None:
        report = grading.compare_answers(scored.questions, key)

    annotated = annotate(rectified, scored.questions, report) if make_overlay else rectified
    return SheetGrading(
        detection=detection,
        grid=grid_result,
        questions=scored.questions,
        rectified=rectified,
        binary=binary,
        annotated=annotated,
        report=report,
        timings=timings,
    )
