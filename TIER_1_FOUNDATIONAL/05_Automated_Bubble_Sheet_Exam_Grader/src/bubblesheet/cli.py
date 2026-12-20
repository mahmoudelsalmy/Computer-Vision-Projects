"""Command-line interface for the bubble-sheet grader."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

from . import detect, grading, template
from .pipeline import grade_image


def _parse_corners(text: Optional[str]) -> Optional[List[List[float]]]:
    if not text:
        return None
    points: List[List[float]] = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"Corner must be 'x,y': {chunk}")
        points.append([float(parts[0]), float(parts[1])])
    if len(points) != 4:
        raise ValueError("Exactly four corners are required, separated by semicolons.")
    return points


def _parse_grid_override(text: Optional[str]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if not text:
        return None
    parts = [float(item) for item in text.replace(";", ",").split(",") if item.strip()]
    if len(parts) != 4:
        raise ValueError("--grid expects x0,y0,step_x,step_y in canonical pixels.")
    return (parts[0], parts[1]), (parts[2], parts[3])


def _load_key(args) -> Optional[List[str]]:
    if args.key_file:
        return grading.load_key(args.key_file, choices=template.N_CHOICES)
    if args.key:
        return grading.parse_key(args.key, choices=template.N_CHOICES)
    return None


def _save_results(result, save_dir: Path, stem: str) -> dict:
    save_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    rectified_path = save_dir / f"{stem}_rectified.png"
    overlay_path = save_dir / f"{stem}_scored.png"
    if not cv2.imwrite(str(rectified_path), result.rectified):
        raise OSError(f"Could not write {rectified_path}")
    if not cv2.imwrite(str(overlay_path), result.annotated):
        raise OSError(f"Could not write {overlay_path}")
    paths["rectified"] = str(rectified_path)
    paths["scored"] = str(overlay_path)
    return paths


def command_grade(args) -> int:
    key = _load_key(args)
    result = grade_image(
        args.image,
        key=key,
        manual_corners=_parse_corners(args.corners),
        grid_override=_parse_grid_override(args.grid),
        min_fill=args.min_fill,
        review_ratio=args.review_ratio,
        refine_grid=not args.no_grid_refine,
        allow_outline_fallback=not args.no_outline_fallback,
    )

    payload = {
        "image": str(args.image),
        "detection": {
            "method": result.detection.method,
            "orientation": result.detection.orientation,
            "page_rotation_deg": result.detection.page_rotation_deg,
            "aspect": round(result.detection.aspect, 4),
        },
        "grid": {
            "source": result.grid.source,
            "matched_ratio": round(result.grid.matched_ratio, 4),
            "bubbles_detected": result.grid.bubble_count,
        },
        "answers": result.answers,
        "status": [question.status for question in result.questions],
        "review_questions": result.review_questions,
    }
    if result.report is not None:
        payload["score"] = result.report.as_dict()

    if args.save_dir:
        payload["files"] = _save_results(result, Path(args.save_dir), Path(args.image).stem)
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json_only:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"image          {args.image}")
    print(f"detection      {result.detection.method} (orientation {result.detection.orientation}, "
          f"page rotation {result.detection.page_rotation_deg} deg)")
    print(f"grid           {result.grid.source}, matched {result.grid.matched_ratio * 100:.1f}% "
          f"of {len(result.grid.cells)} bubbles")
    if result.report is not None:
        print(f"score          {result.report.correct}/{result.report.total} "
              f"({result.report.percent:.1f}%)")
        print(f"review         {result.report.review_questions or 'none'}")
        print(f"blank          {result.report.blank_questions or 'none'}")
    else:
        print(f"review         {result.review_questions or 'none'}")
    print("answers        " + " ".join(letter if letter else "-" for letter in result.answers))
    if args.save_dir:
        print(f"saved          {payload['files']}")
    return 0


def command_detect(args) -> int:
    image = detect.load_image(args.image)
    detection = detect.detect_sheet(
        image,
        manual_corners=_parse_corners(args.corners),
        allow_outline_fallback=not args.no_outline_fallback,
    )
    rectified = detect.rectify(image, detection.corners)
    payload = {
        "image": str(args.image),
        "method": detection.method,
        "orientation": detection.orientation,
        "page_rotation_deg": detection.page_rotation_deg,
        "aspect": round(detection.aspect, 4),
        "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in detection.corners],
        "rectified_size": [rectified.shape[1], rectified.shape[0]],
    }
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"{Path(args.image).stem}_rectified.png"), rectified)
        cv2.imwrite(
            str(save_dir / f"{Path(args.image).stem}_detection.png"),
            detect.draw_detection(image, detection),
        )
        payload["saved_to"] = str(save_dir)
    print(json.dumps(payload, indent=2))
    return 0


def command_render_template(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = template.render(args.width, args.height)
    png_path = out_dir / "answer_sheet_template.png"
    template.save_png(sheet, str(png_path))
    print(f"wrote {png_path} ({args.width}x{args.height})")
    if not args.no_pdf:
        pdf_path = out_dir / "answer_sheet_template.pdf"
        template.save_pdf(sheet, str(pdf_path), args.dpi)
        print(f"wrote {pdf_path} ({args.dpi} dpi)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bubble-sheet-grader",
        description="Rectify a printed multiple-choice answer sheet and grade it.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    grade = subparsers.add_parser("grade", help="Detect, score and grade one sheet.")
    grade.add_argument("image", help="Path to a photograph or scan of the sheet.")
    grade.add_argument("--key", help="Answer key as letters, e.g. ABCDAB.")
    grade.add_argument("--key-file", help="File with the answer key (letters or numbered lines).")
    grade.add_argument("--corners", help="Manual page corners: 'x,y;x,y;x,y;x,y' in source pixels.")
    grade.add_argument(
        "--grid",
        help="Manual grid override in canonical pixels: 'x0,y0,step_x,step_y'.",
    )
    grade.add_argument("--min-fill", type=float, default=0.30, help="Fill ratio that counts as a mark.")
    grade.add_argument(
        "--review-ratio",
        type=float,
        default=0.60,
        help="Second mark this close to the strongest is flagged for review.",
    )
    grade.add_argument("--no-grid-refine", action="store_true", help="Use template cells only.")
    grade.add_argument("--no-outline-fallback", action="store_true", help="Require corner markers.")
    grade.add_argument("--save-dir", help="Write the rectified sheet and scoring overlay here.")
    grade.add_argument("--json", help="Write the full result to this JSON file.")
    grade.add_argument("--json-only", action="store_true", help="Print JSON instead of a summary.")
    grade.set_defaults(func=command_grade)

    detect_cmd = subparsers.add_parser("detect", help="Report sheet detection without scoring.")
    detect_cmd.add_argument("image")
    detect_cmd.add_argument("--corners")
    detect_cmd.add_argument("--no-outline-fallback", action="store_true")
    detect_cmd.add_argument("--save-dir")
    detect_cmd.set_defaults(func=command_detect)

    render = subparsers.add_parser("render-template", help="Regenerate the printable sheet.")
    render.add_argument("--out-dir", default="assets")
    render.add_argument("--width", type=int, default=template.PRINT_WIDTH)
    render.add_argument("--height", type=int, default=template.PRINT_HEIGHT)
    render.add_argument("--dpi", type=int, default=template.PRINT_DPI)
    render.add_argument("--no-pdf", action="store_true")
    render.set_defaults(func=command_render_template)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, detect.SheetDetectionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
