"""Synthetic ground-truth benchmark for the document scanner.

Each case renders a page-like image on a cluttered background, projects it
through a randomised homography (perspective, rotation, scale), applies a
lighting gradient and JPEG compression, and records the exact corner
coordinates of the projected page. The detector in ``src/main.py`` is then run
on that image and its quadrilateral is compared with the ground truth.

Metrics over the whole set:
  detection rate      fraction of cases where a quadrilateral was returned
  success rate        fraction of cases where IoU with the ground truth >= 0.5
  corner error        mean distance, in pixels, between matched corners
  IoU                 polygon intersection over union with the ground truth
  runtime             wall-clock time of the full scan pipeline per image

Usage:
  python scripts/benchmark.py
  python scripts/benchmark.py --cases 120 --seed 20261220
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import scan_document  # noqa: E402

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 1200
PAGE_WIDTH = 620
PAGE_HEIGHT = 860
IOU_SUCCESS_THRESHOLD = 0.5
EXAMPLE_MAX_SIDE = 640
EXAMPLE_JPEG_QUALITY = 72


def render_page(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    """Render a synthetic paper page with headings, text lines and a table."""
    page = np.full((PAGE_HEIGHT, PAGE_WIDTH, 3), 246, dtype=np.uint8)
    texture = nrng.normal(0.0, 2.5, (PAGE_HEIGHT, PAGE_WIDTH, 1)).repeat(3, axis=2)
    page = np.clip(page.astype(np.float32) + texture, 0, 255).astype(np.uint8)
    cv2.rectangle(page, (26, 26), (PAGE_WIDTH - 26, PAGE_HEIGHT - 26), (90, 90, 90), 2)

    cv2.putText(page, "SPECIMEN RECORD", (44, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (35, 35, 35), 2)
    cv2.line(page, (44, 96), (PAGE_WIDTH - 44, 96), (120, 120, 120), 1)

    y = 130
    while y < PAGE_HEIGHT - 210:
        x = 44
        limit = PAGE_WIDTH - 44
        while True:
            word = rng.randint(22, 64)
            if x + word > limit:
                break
            cv2.rectangle(page, (x, y), (x + word, y + 7), (60, 60, 60), -1)
            x += word + rng.randint(7, 13)
        y += 18

    table_top = PAGE_HEIGHT - 190
    for row in range(4):
        top = table_top + row * 38
        cv2.line(page, (44, top), (PAGE_WIDTH - 44, top), (110, 110, 110), 1)
    for column in range(3):
        left = 44 + column * (PAGE_WIDTH - 88) // 3
        cv2.line(page, (left, table_top), (left, table_top + 114), (110, 110, 110), 1)
    cv2.line(page, (PAGE_WIDTH - 44, table_top), (PAGE_WIDTH - 44, table_top + 114),
             (110, 110, 110), 1)
    return page


def render_background(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    """Render a textured background with unrelated high-contrast clutter."""
    base = rng.randint(28, 120)
    background = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), base, dtype=np.uint8)
    gradient = np.linspace(0.82, 1.18, CANVAS_WIDTH, dtype=np.float32)
    background = np.clip(
        background.astype(np.float32) * gradient[None, :, None], 0, 255
    ).astype(np.uint8)

    for _ in range(rng.randint(8, 20)):
        shape = rng.choice(("line", "rect", "ellipse"))
        colour = tuple(int(c) for c in nrng.integers(20, 215, 3))
        if shape == "line":
            p1 = (rng.randint(0, CANVAS_WIDTH), rng.randint(0, CANVAS_HEIGHT))
            p2 = (p1[0] + rng.randint(-320, 320), p1[1] + rng.randint(-320, 320))
            cv2.line(background, p1, p2, colour, rng.randint(1, 4))
        elif shape == "rect":
            x, y = rng.randint(0, CANVAS_WIDTH - 120), rng.randint(0, CANVAS_HEIGHT - 120)
            cv2.rectangle(background, (x, y),
                          (x + rng.randint(30, 120), y + rng.randint(30, 120)),
                          colour, rng.randint(-1, 3))
        else:
            centre = (rng.randint(0, CANVAS_WIDTH), rng.randint(0, CANVAS_HEIGHT))
            axes = (rng.randint(20, 90), rng.randint(20, 90))
            cv2.ellipse(background, centre, axes, rng.randint(0, 180), 0, 360,
                        colour, rng.randint(1, 3))
    return background


def target_quad(rng: random.Random) -> np.ndarray:
    """Return the projected page corners in canvas coordinates (TL, TR, BR, BL)."""
    scale = rng.uniform(0.56, 0.86)
    width = PAGE_WIDTH * scale
    height = PAGE_HEIGHT * scale
    centre_x = CANVAS_WIDTH / 2 + rng.uniform(-0.07, 0.07) * CANVAS_WIDTH
    centre_y = CANVAS_HEIGHT / 2 + rng.uniform(-0.06, 0.06) * CANVAS_HEIGHT

    corners = np.float32([
        [centre_x - width / 2, centre_y - height / 2],
        [centre_x + width / 2, centre_y - height / 2],
        [centre_x + width / 2, centre_y + height / 2],
        [centre_x - width / 2, centre_y + height / 2],
    ])

    angle = np.deg2rad(rng.uniform(-12.0, 12.0))
    rotation = np.float32([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle), np.cos(angle)]])
    corners = (corners - [centre_x, centre_y]) @ rotation.T + [centre_x, centre_y]

    jitter = 0.045 * min(width, height)
    corners += np.float32([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)]
                           for _ in range(4)])
    return corners.astype(np.float32)


def compose_case(rng: random.Random,
                 nrng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Render one benchmark case and return (image, ground-truth corners)."""
    background = render_background(rng, nrng).astype(np.float32)
    page = render_page(rng, nrng)
    quad = target_quad(rng)

    source = np.float32([[0, 0], [PAGE_WIDTH - 1, 0],
                         [PAGE_WIDTH - 1, PAGE_HEIGHT - 1], [0, PAGE_HEIGHT - 1]])
    matrix = cv2.getPerspectiveTransform(source, quad)
    warped_page = cv2.warpPerspective(page, matrix, (CANVAS_WIDTH, CANVAS_HEIGHT),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full((PAGE_HEIGHT, PAGE_WIDTH), 255, np.uint8),
                               matrix, (CANVAS_WIDTH, CANVAS_HEIGHT),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha = (cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0)[..., None]

    shadow = cv2.GaussianBlur(mask, (0, 0), 14).astype(np.float32) / 255.0
    background *= (1.0 - 0.35 * shadow)[..., None]
    canvas = background * (1.0 - alpha) + warped_page.astype(np.float32) * alpha

    gy, gx = np.mgrid[0:CANVAS_HEIGHT, 0:CANVAS_WIDTH].astype(np.float32)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    amplitude = rng.uniform(0.10, 0.34)
    ramp = (np.cos(angle) * gx / CANVAS_WIDTH + np.sin(angle) * gy / CANVAS_HEIGHT)
    canvas *= (1.0 + amplitude * (ramp - 0.5) * 2.0)[..., None]

    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    canvas = np.clip(canvas.astype(np.float32)
                     + nrng.normal(0.0, rng.uniform(1.5, 4.5), canvas.shape),
                     0, 255).astype(np.uint8)

    quality = rng.randint(55, 90)
    encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), quality])[1]
    canvas = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return canvas, quad


def match_corners(detected: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Reorder detected corners to minimise total distance to the ground truth."""
    best, best_cost = None, float("inf")
    for permutation in itertools.permutations(range(4)):
        candidate = detected[list(permutation)]
        cost = float(np.sum(np.linalg.norm(candidate - truth, axis=1)))
        if cost < best_cost:
            best, best_cost = candidate, cost
    return best


def _clip_polygon(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex subject polygon by a convex clipper."""
    output = [tuple(point) for point in subject]
    for index in range(len(clipper)):
        if not output:
            return np.empty((0, 2), dtype=np.float64)
        start = clipper[index]
        end = clipper[(index + 1) % len(clipper)]
        edge = end - start

        def inside(point):
            return edge[0] * (point[1] - start[1]) - edge[1] * (point[0] - start[0]) >= 0

        clipped = []
        for position in range(len(output)):
            current = output[position]
            following = output[(position + 1) % len(output)]
            if inside(current):
                clipped.append(current)
                if not inside(following):
                    clipped.append(_intersection(start, end, current, following))
            elif inside(following):
                clipped.append(_intersection(start, end, current, following))
        output = clipped
    return np.asarray(output, dtype=np.float64)


def _intersection(a1, a2, b1, b2):
    x1, y1 = a1
    x2, y2 = a2
    x3, y3 = b1
    x4, y4 = b2
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-12:
        return b2
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def polygon_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Exact IoU of two convex quadrilaterals."""
    intersection = polygon_area(_clip_polygon(first.astype(np.float64),
                                             second.astype(np.float64)))
    union = polygon_area(first.astype(np.float64)) + polygon_area(
        second.astype(np.float64)) - intersection
    return 0.0 if union <= 0 else float(intersection / union)


def _downscale(image: np.ndarray, max_side: int = EXAMPLE_MAX_SIDE) -> np.ndarray:
    """Shrink an image so the committed example files stay small."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(2, round(width * scale)), max(2, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def run_case(index: int, seed: int, cases_dir: Path | None,
             examples_dir: Path | None, examples: int) -> dict:
    """Render, scan and score a single case."""
    case_seed = seed * 1_000_003 + index
    rng = random.Random(case_seed)
    nrng = np.random.default_rng(case_seed)
    image, truth = compose_case(rng, nrng)
    if cases_dir is not None:
        cv2.imwrite(str(cases_dir / f"case_{index:03d}.jpg"), image)

    started = time.perf_counter()
    try:
        colour, binary, _, corners = scan_document(image)
    except RuntimeError:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {"case": index, "detected": False, "runtime_ms": elapsed_ms,
                "iou": 0.0, "corner_error_px": None,
                "truth": truth.round(2).tolist()}
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    matched = match_corners(np.asarray(corners, dtype=np.float32), truth)
    error = float(np.mean(np.linalg.norm(matched - truth, axis=1)))
    iou = quad_iou(matched, truth)

    if examples_dir is not None and index < examples:
        jpeg = [int(cv2.IMWRITE_JPEG_QUALITY), EXAMPLE_JPEG_QUALITY]
        cv2.imwrite(str(examples_dir / f"case_{index:03d}_input.jpg"),
                    _downscale(image), jpeg)
        cv2.imwrite(str(examples_dir / f"case_{index:03d}_scan_color.jpg"),
                    _downscale(colour), jpeg)
        cv2.imwrite(str(examples_dir / f"case_{index:03d}_scan_bw.png"),
                    _downscale(binary))
        if index == 0:
            overlay = image.copy()
            cv2.polylines(overlay, [np.round(truth).astype(np.int32)], True,
                          (0, 200, 0), 2)
            cv2.polylines(overlay, [np.round(matched).astype(np.int32)], True,
                          (0, 0, 255), 2)
            cv2.imwrite(str(examples_dir / f"case_{index:03d}_corners.jpg"),
                        _downscale(overlay), jpeg)

    return {"case": index, "detected": True, "runtime_ms": elapsed_ms,
            "iou": iou, "corner_error_px": error,
            "truth": truth.round(2).tolist(),
            "detected_corners": matched.round(2).tolist()}


def summarise(results: list[dict]) -> dict:
    total = len(results)
    detected = [row for row in results if row["detected"]]
    successful = [row for row in detected if row["iou"] >= IOU_SUCCESS_THRESHOLD]
    runtimes = [row["runtime_ms"] for row in results]
    sorted_runtime = sorted(runtimes)
    p95 = sorted_runtime[min(len(sorted_runtime) - 1,
                             int(round(0.95 * (len(sorted_runtime) - 1))))]

    def mean(values):
        return float(statistics.fmean(values)) if values else None

    def median(values):
        return float(statistics.median(values)) if values else None

    return {
        "cases": total,
        "detection_rate": len(detected) / total,
        "success_rate": len(successful) / total,
        "mean_corner_error_px": mean([row["corner_error_px"] for row in successful]),
        "median_corner_error_px": median([row["corner_error_px"] for row in successful]),
        "mean_iou": mean([row["iou"] for row in detected]),
        "median_iou": median([row["iou"] for row in detected]),
        "mean_runtime_ms": mean(runtimes),
        "median_runtime_ms": median(runtimes),
        "p95_runtime_ms": p95,
        "failures": {
            "no_detection": total - len(detected),
            "low_iou": len(detected) - len(successful),
        },
    }


def draw_histogram(values: list[float], path: Path, bins: int = 20,
                   width: int = 760, height: int = 340) -> None:
    """Draw a corner-error histogram with OpenCV so no extra dependency is needed."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    upper = max(10.0, float(np.percentile(values, 99)) if values else 10.0)
    counts, _ = np.histogram(np.clip(values, 0, upper), bins=bins, range=(0, upper))
    peak = max(1, int(counts.max()))
    left, right, top, bottom = 66, width - 24, 40, height - 58
    plot_width = right - left
    plot_height = bottom - top

    for fraction in (0.0, 0.5, 1.0):
        y = int(bottom - fraction * plot_height)
        cv2.line(canvas, (left, y), (right, y), (215, 215, 215), 1)
        cv2.putText(canvas, f"{int(round(fraction * peak))}", (left - 34, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)

    bar_width = plot_width / bins
    for index, count in enumerate(counts):
        bar_height = int(round(plot_height * count / peak))
        x0 = int(left + index * bar_width) + 1
        x1 = int(left + (index + 1) * bar_width) - 1
        if count:
            cv2.rectangle(canvas, (x0, bottom - bar_height), (x1, bottom),
                          (96, 124, 190), -1)

    cv2.rectangle(canvas, (left, top), (right, bottom), (150, 150, 150), 1)
    for fraction in (0.0, 0.5, 1.0):
        x = int(left + fraction * plot_width)
        cv2.line(canvas, (x, bottom), (x, bottom + 4), (150, 150, 150), 1)
        label = f"{fraction * upper:.0f}"
        cv2.putText(canvas, label, (x - 10, bottom + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)

    cv2.putText(canvas, "corner localisation error (px)", (left, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    cv2.putText(canvas, "cases", (left - 52, top - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (40, 40, 40), 1)
    cv2.putText(canvas,
                f"{len(values)} successful detections, {bins} bins, 99th percentile cut at {upper:.0f} px",
                (left, top - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
    cv2.imwrite(str(path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=120, help="number of cases")
    parser.add_argument("--seed", type=int, default=20261220, help="random seed")
    parser.add_argument("--results", type=Path,
                        default=Path("docs/results/benchmark_results.json"))
    parser.add_argument("--cases-dir", type=Path, default=None,
                        help="optional directory that keeps every rendered case")
    parser.add_argument("--examples", type=int, default=0,
                        help="number of leading cases to save as example outputs")
    parser.add_argument("--examples-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.cases < 1:
        parser.error("--cases must be at least 1")
    args.results.parent.mkdir(parents=True, exist_ok=True)
    if args.cases_dir is not None:
        args.cases_dir.mkdir(parents=True, exist_ok=True)
    if args.examples and args.examples_dir is None:
        parser.error("--examples requires --examples-dir")
    if args.examples_dir is not None:
        args.examples_dir.mkdir(parents=True, exist_ok=True)

    results = [run_case(index, args.seed, args.cases_dir, args.examples_dir,
                        args.examples) for index in range(args.cases)]
    metrics = summarise(results)

    payload = {
        "benchmark": "synthetic-document-ground-truth",
        "seed": args.seed,
        "canvas": [CANVAS_WIDTH, CANVAS_HEIGHT],
        "page": [PAGE_WIDTH, PAGE_HEIGHT],
        "iou_success_threshold": IOU_SUCCESS_THRESHOLD,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "metrics": metrics,
        "cases": results,
    }
    args.results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    errors = [row["corner_error_px"] for row in results
              if row["detected"] and row["iou"] >= IOU_SUCCESS_THRESHOLD]
    if args.examples_dir is not None and errors:
        draw_histogram(errors, args.examples_dir / "corner_error_histogram.png")

    print(f"cases               : {metrics['cases']}")
    print(f"detection rate      : {metrics['detection_rate']:.3f}")
    print(f"success rate (IoU>={IOU_SUCCESS_THRESHOLD:.2f}): {metrics['success_rate']:.3f}")
    print(f"mean corner error   : {metrics['mean_corner_error_px']:.2f} px")
    print(f"median corner error : {metrics['median_corner_error_px']:.2f} px")
    print(f"mean IoU            : {metrics['mean_iou']:.4f}")
    print(f"median IoU          : {metrics['median_iou']:.4f}")
    print(f"mean runtime        : {metrics['mean_runtime_ms']:.2f} ms")
    print(f"p95 runtime         : {metrics['p95_runtime_ms']:.2f} ms")
    print(f"failures            : {metrics['failures']}")
    print(f"results written     : {args.results}")


if __name__ == "__main__":
    main()
