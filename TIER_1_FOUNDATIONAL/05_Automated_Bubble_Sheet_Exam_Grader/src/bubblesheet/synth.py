"""Synthetic sheet generation for tests and for the accuracy evaluation.

Nothing in the grading pipeline imports this module. It renders filled copies
of the committed template and, optionally, degrades them into something that
resembles a phone photograph (perspective, uneven light, shadow, blur, sensor
noise and JPEG compression), so that detection, scoring and grading can be
measured against known answers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import template


def random_marks(
    rng: np.random.Generator,
    questions: int = template.N_QUESTIONS,
    choices: int = template.N_CHOICES,
    blank_rate: float = 0.05,
    multiple_rate: float = 0.04,
) -> Tuple[List[List[int]], List[Optional[str]]]:
    """Return filled choice indices per question and the expected answer letter."""
    marks: List[List[int]] = []
    truth: List[Optional[str]] = []
    for _ in range(questions):
        draw = rng.random()
        if draw < blank_rate:
            marks.append([])
            truth.append(None)
        elif draw < blank_rate + multiple_rate:
            pair = sorted(int(index) for index in rng.choice(choices, size=2, replace=False))
            marks.append(pair)
            truth.append(None)
        else:
            choice = int(rng.integers(0, choices))
            marks.append([choice])
            truth.append(template.CHOICE_LETTERS[choice])
    return marks, truth


def fill_sheet(
    marks: Sequence[Sequence[int]],
    size: Tuple[int, int] = (template.CANONICAL_WIDTH, template.CANONICAL_HEIGHT),
    rng: Optional[np.random.Generator] = None,
    jitter: float = 0.12,
    ink: int = 40,
) -> np.ndarray:
    """Render the template and fill the requested bubbles.

    ``marks[question]`` lists the choice indices to fill. Jitter moves and
    resizes the mark slightly so it does not sit perfectly centred, which is
    what a hand-filled sheet looks like.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    sheet = template.render(size[0], size[1])
    geometry = template.layout(size[0], size[1])
    cells = {(cell["question"], cell["choice"]): cell for cell in geometry["cells"]}
    for question, choices in enumerate(marks):
        for choice in choices:
            cell = cells[(question, int(choice))]
            cx, cy = cell["center"]
            radius = cell["radius"]
            offset_x = rng.normal(0.0, jitter * radius)
            offset_y = rng.normal(0.0, jitter * radius)
            scale = rng.uniform(0.82, 0.98)
            axes = (int(round(radius * scale)), int(round(radius * scale * rng.uniform(0.9, 1.0))))
            shade = int(np.clip(ink + rng.normal(0, 8), 15, 110))
            cv2.ellipse(
                sheet,
                (int(round(cx + offset_x)), int(round(cy + offset_y))),
                axes,
                float(rng.uniform(0, 180)),
                0,
                360,
                (shade, shade, shade),
                -1,
                cv2.LINE_AA,
            )
    return sheet


def simulate_capture(
    sheet: np.ndarray,
    rng: np.random.Generator,
    corner_jitter: float = 0.05,
    scale: float = 1.35,
    blur: float = 1.0,
    noise: float = 5.0,
    jpeg_quality: int = 75,
    downscale: float = 1.0,
    shadow_strength: float = 0.25,
) -> np.ndarray:
    """Place the sheet on a desk and degrade it towards a phone photograph."""
    height, width = sheet.shape[:2]
    canvas_height = int(height * scale)
    canvas_width = int(width * scale)

    background = np.full((canvas_height, canvas_width, 3), 205, np.float32)
    background += rng.normal(0.0, 5.0, background.shape).astype(np.float32)
    canvas = np.clip(background, 0, 255).astype(np.uint8)

    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    margin_x = (canvas_width - width) / 2.0
    margin_y = (canvas_height - height) / 2.0
    step = corner_jitter * min(width, height)
    destination = np.float32(
        [
            [margin_x + rng.uniform(-step, step), margin_y + rng.uniform(-step, step)],
            [margin_x + width + rng.uniform(-step, step), margin_y + rng.uniform(-step, step)],
            [margin_x + width + rng.uniform(-step, step), margin_y + height + rng.uniform(-step, step)],
            [margin_x + rng.uniform(-step, step), margin_y + height + rng.uniform(-step, step)],
        ]
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(
        sheet, matrix, (canvas_width, canvas_height), flags=cv2.INTER_CUBIC, borderValue=(205, 205, 205)
    )
    mask = cv2.warpPerspective(
        np.full((height, width), 255, np.uint8), matrix, (canvas_width, canvas_height)
    )
    canvas[mask > 127] = warped[mask > 127]

    yy, xx = np.mgrid[0:canvas_height, 0:canvas_width].astype(np.float32)
    ramp = (
        1.0
        + rng.uniform(-0.22, 0.22) * (xx / canvas_width - 0.5)
        + rng.uniform(-0.22, 0.22) * (yy / canvas_height - 0.5)
    )
    canvas = np.clip(canvas.astype(np.float32) * ramp[..., None], 0, 255)

    shadow = np.zeros((canvas_height, canvas_width), np.float32)
    cv2.ellipse(
        shadow,
        (int(canvas_width * rng.uniform(0.15, 0.85)), int(canvas_height * rng.uniform(0.15, 0.85))),
        (int(canvas_width * rng.uniform(0.15, 0.35)), int(canvas_height * rng.uniform(0.08, 0.22))),
        float(rng.uniform(0, 180)),
        0,
        360,
        1.0,
        -1,
    )
    shadow = cv2.GaussianBlur(shadow, (0, 0), canvas_width * 0.05)
    canvas = np.clip(canvas * (1.0 - shadow_strength * shadow[..., None]), 0, 255)

    if blur > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), blur)
    if noise > 0:
        canvas = np.clip(canvas + rng.normal(0.0, noise, canvas.shape), 0, 255)
    result = canvas.astype(np.uint8)

    if downscale != 1.0:
        result = cv2.resize(result, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def make_case(
    seed: int,
    captured: bool = True,
    questions: int = template.N_QUESTIONS,
    choices: int = template.N_CHOICES,
) -> Tuple[np.ndarray, Dict]:
    """Return one image and its ground truth for the given seed."""
    rng = np.random.default_rng(seed)
    marks, truth = random_marks(rng, questions=questions, choices=choices)
    sheet = fill_sheet(marks, rng=rng)
    if captured:
        sheet = simulate_capture(sheet, rng)
    ground_truth = {
        "seed": seed,
        "captured": captured,
        "questions": questions,
        "choices": choices,
        "marks": marks,
        "answers": truth,
    }
    return sheet, ground_truth
