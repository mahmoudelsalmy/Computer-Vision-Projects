"""Layout definition and renderer for the printable answer sheet.

Every geometric constant is a fraction of the page width or height, so one
description drives both the print file (300 dpi) and the canonical image that
scans are rectified to (150 dpi). The grader and the printed sheet therefore
agree on the bubble positions by construction.

The page carries four corner markers. Three are solid squares and the
bottom-left marker is a solid circle, which makes the sheet's orientation
recoverable from a photograph: the four squares alone would be identical under
a 180 degree rotation.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

CANONICAL_WIDTH = 1240
CANONICAL_HEIGHT = 1754

PRINT_DPI = 300
PRINT_WIDTH = 2480
PRINT_HEIGHT = 3508

N_QUESTIONS = 40
N_CHOICES = 5
CHOICE_LETTERS = "ABCDE"
ROWS_PER_COLUMN = 20

COLUMN_X = (0.170, 0.570)
QUESTION_LABEL_X = (0.118, 0.518)
ROW_PITCH = 0.0335
GRID_TOP = 0.218
CHOICE_PITCH = 0.0585
BUBBLE_RADIUS = 0.0152

MARKER_SIZE = 0.040
MARKER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
MARKER_SHAPES = ("square", "square", "square", "circle")
MARKER_CENTERS = (
    (0.072, 0.046),
    (0.928, 0.046),
    (0.928, 0.954),
    (0.072, 0.954),
)

INK = (25, 25, 25)


def layout(width: int = CANONICAL_WIDTH, height: int = CANONICAL_HEIGHT) -> Dict:
    """Return pixel geometry for the sheet at the requested resolution."""
    radius = BUBBLE_RADIUS * width
    cells: List[Dict] = []
    for question in range(N_QUESTIONS):
        column = question // ROWS_PER_COLUMN
        row = question % ROWS_PER_COLUMN
        cy = (GRID_TOP + row * ROW_PITCH) * height
        for choice in range(N_CHOICES):
            cx = (COLUMN_X[column] + choice * CHOICE_PITCH) * width
            cells.append(
                {
                    "question": question,
                    "choice": choice,
                    "center": (cx, cy),
                    "radius": radius,
                }
            )
    markers = [
        {
            "name": name,
            "shape": shape,
            "center": (x * width, y * height),
            "size": MARKER_SIZE * width,
        }
        for name, shape, (x, y) in zip(MARKER_NAMES, MARKER_SHAPES, MARKER_CENTERS)
    ]
    return {
        "width": width,
        "height": height,
        "cells": cells,
        "markers": markers,
        "questions": N_QUESTIONS,
        "choices": N_CHOICES,
        "radius": radius,
        "row_pitch": ROW_PITCH * height,
        "choice_pitch": CHOICE_PITCH * width,
        "marker_size": MARKER_SIZE * width,
    }


def cell_centers(width: int = CANONICAL_WIDTH, height: int = CANONICAL_HEIGHT) -> np.ndarray:
    """Return an (N_QUESTIONS, N_CHOICES, 2) array of bubble centres."""
    cells = layout(width, height)["cells"]
    points = np.array([cell["center"] for cell in cells], dtype=np.float32)
    return points.reshape(N_QUESTIONS, N_CHOICES, 2)


def _text(
    image: np.ndarray,
    text: str,
    origin: Tuple[float, float],
    scale: float,
    thickness: int = 1,
    align: str = "left",
    color: Tuple[int, int, int] = INK,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    height, width = image.shape[:2]
    (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = int(round(origin[0] * width))
    if align == "center":
        x -= text_w // 2
    elif align == "right":
        x -= text_w
    y = int(round(origin[1] * height))
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _rule(image: np.ndarray, y: float, x0: float = 0.08, x1: float = 0.92, thickness: int = 1) -> None:
    height, width = image.shape[:2]
    cv2.line(
        image,
        (int(round(x0 * width)), int(round(y * height))),
        (int(round(x1 * width)), int(round(y * height))),
        INK,
        thickness,
        cv2.LINE_AA,
    )


def _field(image: np.ndarray, label: str, origin: Tuple[float, float], scale: float, span: float) -> None:
    _text(image, label, origin, scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (label_w, _), _ = cv2.getTextSize(label, font, scale, 1)
    height, width = image.shape[:2]
    x0 = int(round(origin[0] * width)) + label_w + int(round(8 * width / CANONICAL_WIDTH))
    x1 = x0 + int(round(span * width))
    y = int(round(origin[1] * height)) + int(round(4 * width / CANONICAL_WIDTH))
    cv2.line(image, (x0, y), (x1, y), INK, 1, cv2.LINE_AA)


def render(width: int = PRINT_WIDTH, height: int = PRINT_HEIGHT) -> np.ndarray:
    """Render the answer sheet at the requested pixel size."""
    geometry = layout(width, height)
    image = np.full((height, width, 3), 255, np.uint8)
    scale = width / float(CANONICAL_WIDTH)

    for marker in geometry["markers"]:
        cx, cy = marker["center"]
        half = marker["size"] / 2.0
        if marker["shape"] == "square":
            cv2.rectangle(
                image,
                (int(round(cx - half)), int(round(cy - half))),
                (int(round(cx + half)), int(round(cy + half))),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(
                image,
                (int(round(cx)), int(round(cy))),
                int(round(half)),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )

    _text(image, "COMPUTER VISION CAPSTONE", (0.5, 0.066), 0.78 * scale, 2, align="center")
    _text(image, "Multiple-Choice Answer Sheet", (0.5, 0.088), 0.58 * scale, 1, align="center")
    _rule(image, 0.100, thickness=max(1, int(round(1 * scale))))
    _field(image, "Name:", (0.100, 0.124), 0.46 * scale, 0.320)
    _field(image, "Student ID:", (0.560, 0.124), 0.46 * scale, 0.290)
    _field(image, "Date:", (0.100, 0.148), 0.46 * scale, 0.320)
    _field(image, "Group:", (0.560, 0.148), 0.46 * scale, 0.290)
    _text(
        image,
        "Fill exactly one bubble per question with a dark pen or pencil. "
        "Keep the sheet flat and the four corner markers visible.",
        (0.100, 0.172),
        0.36 * scale,
        1,
    )
    _rule(image, 0.182)

    for column, letter in enumerate(CHOICE_LETTERS):
        for block in range(2):
            _text(
                image,
                letter,
                (COLUMN_X[block] + column * CHOICE_PITCH, 0.196),
                0.40 * scale,
                1,
                align="center",
            )

    for cell in geometry["cells"]:
        cv2.circle(
            image,
            (int(round(cell["center"][0])), int(round(cell["center"][1]))),
            int(round(cell["radius"])),
            INK,
            max(1, int(round(2.0 * scale))),
            cv2.LINE_AA,
        )

    for question in range(N_QUESTIONS):
        column = question // ROWS_PER_COLUMN
        row = question % ROWS_PER_COLUMN
        y = GRID_TOP + row * ROW_PITCH + 0.0072
        _text(image, str(question + 1), (QUESTION_LABEL_X[column], y), 0.36 * scale, 1, align="right")

    _rule(image, 0.882)
    _text(
        image,
        "Answer sheet template v1.0 - 40 questions, 5 choices. "
        "Layout defined in src/bubblesheet/template.py.",
        (0.100, 0.900),
        0.32 * scale,
        1,
    )
    _text(
        image,
        "Marks outside the bubbles are ignored. Folded, torn or steeply photographed "
        "sheets may need manual review.",
        (0.100, 0.916),
        0.32 * scale,
        1,
    )
    return image


def save_png(image: np.ndarray, path: str) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def save_pdf(image: np.ndarray, path: str, dpi: int = PRINT_DPI) -> None:
    """Write the rendered sheet as a single-page PDF at the given print density."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("Pillow is required to export the PDF template.") from exc
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(str(path), "PDF", resolution=float(dpi))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render the answer-sheet template.")
    parser.add_argument("--out-dir", default="assets")
    parser.add_argument("--width", type=int, default=PRINT_WIDTH)
    parser.add_argument("--height", type=int, default=PRINT_HEIGHT)
    parser.add_argument("--dpi", type=int, default=PRINT_DPI)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    from pathlib import Path

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = render(args.width, args.height)
    png_path = out_dir / "answer_sheet_template.png"
    save_png(sheet, str(png_path))
    print(f"wrote {png_path} ({args.width}x{args.height})")
    if not args.no_pdf:
        pdf_path = out_dir / "answer_sheet_template.pdf"
        save_pdf(sheet, str(pdf_path), args.dpi)
        print(f"wrote {pdf_path} ({args.dpi} dpi)")
