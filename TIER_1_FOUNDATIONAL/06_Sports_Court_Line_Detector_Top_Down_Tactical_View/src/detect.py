"""Automatic court detection by ranking quadrilaterals formed from lines.

The detector works on line geometry alone:

1. isolate the painted lines and reduce them to a small set of infinite lines
   (:mod:`lines`);
2. intersect every pair of lines to get a pool of candidate corners;
3. enumerate the quadrilaterals that four lines can form, reject the degenerate
   ones, and rank what is left by how well its four edges are supported by
   paint;
4. score the survivors properly by warping the *known* court template through
   the candidate homography and measuring how much of it lands on detected
   paint, which tests all nine painted lines at once rather than just the four
   boundary edges;
5. refine each edge with a robust line fit through its supporting pixels and
   score again.

Ranking against the court template is what makes the exhaustive search
affordable: the four boundary lines do not have to be guessed, they only have to
win.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

import court
import geometry
import lines as line_utils

#: Only the strongest lines by total segment length are searched.
MAX_LINES = 16
#: Scale used to rasterise the model court while scoring candidates.
MODEL_PIXELS_PER_METRE = 20.0
#: Border of the model mask, so boundary lines are not clipped.
MODEL_MASK_MARGIN_PX = 2
#: Distance in pixels within which a model line counts as supported.
SUPPORT_TOLERANCE_PX = 2.5
#: Candidates kept for the full template score, after the cheap edge ranking.
SHORTLIST_SIZE = 60
#: Largest share of a candidate court's interior that may be classified as paint.
MAX_INTERIOR_PAINT = 0.25
#: Candidates below this template score are rejected as "no court found".
MIN_SCORE = 0.50
#: How many of the best candidates get edge refinement and a second score.
REFINE_TOP_K = 4


@dataclass
class CourtDetection:
    """A detected court quadrilateral and the evidence behind it."""

    corners: np.ndarray            # (4, 2) image pixels, ordered TL, TR, BR, BL
    canvas_order: np.ndarray       # the same corners in the order used for the warp
    homography: np.ndarray         # image pixels -> canonical canvas
    score: float                   # combined score in [0, 1]
    template_score: float          # fraction of model line pixels that are supported
    edge_score: float              # fraction of the quad's edges covered by paint
    method: str                    # "automatic" or "manual"
    pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE
    line_count: int = 0
    candidates: int = 0
    reason: str = ""
    lines: list = field(default_factory=list)
    line_mask: np.ndarray | None = None


def balanced_line_subset(lines: list[line_utils.Line], max_lines: int = MAX_LINES) -> list[line_utils.Line]:
    """Reserve line-search capacity for both dominant court directions.

    A global support cutoff can spend the entire line budget on one family and
    discard weaker lines from the perpendicular family. This deterministic
    two-cluster strategy is experimental; the default remains global support
    until a real-frame evaluation confirms the change.
    """
    if max_lines <= 0:
        raise ValueError("max_lines must be positive")
    if len(lines) <= max_lines:
        return list(lines)
    first = lines[0]
    second = max(lines[1:], key=lambda line: _line_angle_difference(first.theta, line.theta))
    if _line_angle_difference(first.theta, second.theta) < np.deg2rad(15.0):
        return list(lines[:max_lines])
    centres = [first.theta, second.theta]
    assignments = np.zeros(len(lines), dtype=np.int64)
    for _ in range(8):
        for index, line in enumerate(lines):
            distances = [_line_angle_difference(line.theta, centre) for centre in centres]
            assignments[index] = int(np.argmin(distances))
        updated = []
        for family in (0, 1):
            members = [lines[i] for i in range(len(lines)) if assignments[i] == family]
            if not members:
                updated.append(centres[family])
                continue
            weights = np.asarray([max(line.support, 1.0) for line in members])
            angles = np.asarray([line.theta for line in members])
            x = float(np.sum(weights * np.cos(2.0 * angles)))
            y = float(np.sum(weights * np.sin(2.0 * angles)))
            updated.append((0.5 * np.arctan2(y, x)) % np.pi)
        centres = updated
    quota = max_lines // 2
    selected, selected_ids = [], set()
    for family in (0, 1):
        members = [(i, line) for i, line in enumerate(lines) if assignments[i] == family]
        members.sort(key=lambda pair: -pair[1].support)
        for index, line in members[:quota]:
            selected.append(line)
            selected_ids.add(index)
    remaining = [(i, line) for i, line in enumerate(lines) if i not in selected_ids]
    remaining.sort(key=lambda pair: -pair[1].support)
    selected.extend(line for _, line in remaining[:max_lines - len(selected)])
    return sorted(selected, key=lambda line: -line.support)


def _line_angle_difference(first: float, second: float) -> float:
    delta = (first - second) % np.pi
    return min(delta, np.pi - delta)


def detect_court(image: np.ndarray,
                 pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE,
                 min_score: float = MIN_SCORE,
                 line_selection: str = "support") -> CourtDetection | None:
    """Find the doubles court in ``image``.

    Returns ``None`` when no quadrilateral scores above ``min_score``; the
    caller should then fall back to manual corners.
    """
    if image is None or image.size == 0:
        raise ValueError("empty image")

    height, width = image.shape[:2]
    mask = line_utils.build_line_mask(image)
    all_lines = line_utils.merge_segments(line_utils.extract_segments(mask))
    if line_selection == "support":
        merged = all_lines[:MAX_LINES]
    elif line_selection == "balanced":
        merged = balanced_line_subset(all_lines, MAX_LINES)
    else:
        raise ValueError("line_selection must be 'support' or 'balanced'")
    if len(merged) < 4:
        return None

    distance = _support_distance(mask)
    model = court.labelled_line_mask(MODEL_PIXELS_PER_METRE,
                                     margin_px=MODEL_MASK_MARGIN_PX)

    shortlist = _shortlist_quads(merged, distance, image.shape[:2])
    if not shortlist:
        return None

    scored = []
    for edge_score, quad in shortlist:
        for assignment, homography in geometry.canvas_assignments(quad):
            score = _score_candidate(quad, homography, model, distance,
                                     pixels_per_metre, (height, width))
            if score is not None:
                scored.append((score, quad, assignment, homography))
    if not scored:
        return None

    scored.sort(key=lambda item: -item[0])
    mask_points = np.argwhere(mask > 0)[:, ::-1].astype(np.float64)

    best = scored[0]
    for _, quad, _, _ in scored[:REFINE_TOP_K]:
        refined = _refine_quad(quad, mask_points)
        if refined is None:
            continue
        try:
            refined = geometry.validate_quad(refined, image.shape[:2])
        except geometry.CourtGeometryError:
            continue
        for assignment, homography in geometry.canvas_assignments(refined):
            score = _score_candidate(refined, homography, model, distance,
                                     pixels_per_metre, (height, width))
            if score is not None and score > best[0]:
                best = (score, refined, assignment, homography)

    score, quad, assignment, homography = best
    if score < min_score:
        return None

    template_score, edge_score = _score_parts(quad, homography, model, distance,
                                              pixels_per_metre, (height, width))
    return CourtDetection(
        corners=quad,
        canvas_order=assignment,
        homography=homography,
        score=float(score),
        template_score=float(template_score),
        edge_score=float(edge_score),
        method="automatic",
        pixels_per_metre=pixels_per_metre,
        line_count=len(merged),
        candidates=len(shortlist),
        lines=merged,
        line_mask=mask,
    )


def detection_from_corners(corners: np.ndarray,
                           image_shape: tuple[int, int],
                           pixels_per_metre: float = court.DEFAULT_PIXELS_PER_METRE) -> CourtDetection:
    """Build a detection from manually supplied corners.

    Corners must be given in court order: the first two on one baseline, running
    along it, then the other baseline. This is the fallback for frames the
    automatic search cannot handle - heavy occlusion, a court partly out of
    frame, unusual paint, or a camera angle that leaves too few long lines.
    """
    ordered = geometry.validate_quad(np.asarray(corners, dtype=np.float64),
                                     image_shape, min_area_fraction=0.0)
    homography = geometry.court_homography(ordered, pixels_per_metre)
    return CourtDetection(
        corners=ordered,
        canvas_order=ordered,
        homography=homography,
        score=1.0,
        template_score=float("nan"),
        edge_score=float("nan"),
        method="manual",
        pixels_per_metre=pixels_per_metre,
    )


def _shortlist_quads(lines: list[line_utils.Line], distance: np.ndarray,
                     image_shape: tuple[int, int]) -> list[tuple[float, np.ndarray]]:
    """Rank quadrilaterals by edge support and keep the best ones.

    Every set of four lines is considered. The four lines can be paired into two
    pairs in three ways, and each pairing gives a different quadrilateral, so all
    three are tried. This makes no assumption about which lines are parallel in
    the image, which matters because a strongly oblique view can put the two
    sidelines of one family 90 degrees apart.
    """
    count = len(lines)
    intersections: dict[tuple[int, int], np.ndarray | None] = {}
    for i, j in combinations(range(count), 2):
        point = lines[i].intersect(lines[j])
        if point is None or not np.all(np.isfinite(point)):
            intersections[(i, j)] = None
        else:
            intersections[(i, j)] = point

    height, width = image_shape
    ranked: list[tuple[float, np.ndarray]] = []
    for subset in combinations(range(count), 4):
        a, b, c, d = subset
        for pairing in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            (i, j), (k, m) = pairing
            corners = [intersections.get(_key(i, k)), intersections.get(_key(i, m)),
                       intersections.get(_key(j, k)), intersections.get(_key(j, m))]
            if any(point is None for point in corners):
                continue
            quad = np.asarray(corners, dtype=np.float64)
            if not np.all(np.isfinite(quad)):
                continue
            if np.abs(quad).max() > 20.0 * max(width, height):
                continue
            try:
                ordered = geometry.validate_quad(quad, image_shape,
                                                 min_area_fraction=0.03,
                                                 max_area_fraction=0.97)
            except geometry.CourtGeometryError:
                continue
            edge_score = _edge_support(ordered, distance, image_shape)
            if edge_score < 0.45:
                continue
            ranked.append((edge_score, ordered))

    # Ties on edge support are common, and the court is the largest quad whose
    # four edges are all paint, so area breaks them.
    ranked.sort(key=lambda item: (-item[0], -geometry.polygon_area(item[1])))
    return ranked[:SHORTLIST_SIZE]


def _key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _support_distance(mask: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest detected line pixel."""
    return cv2.distanceTransform(255 - (mask > 0).astype(np.uint8) * 255,
                                 cv2.DIST_L2, 3)


def _model_to_image(homography: np.ndarray, pixels_per_metre: float) -> np.ndarray:
    """Matrix warping the model line mask (at the model scale) into the image."""
    canvas_to_image = np.linalg.inv(homography)
    return (canvas_to_image
            @ court.world_to_canvas_matrix(pixels_per_metre)
            @ court.model_to_world_matrix(MODEL_PIXELS_PER_METRE, MODEL_MASK_MARGIN_PX))


def _edge_support(quad: np.ndarray, distance: np.ndarray,
                  image_size: tuple[int, int], samples: int = 24) -> float:
    """Fraction of the quadrilateral's boundary that lies on detected paint."""
    height, width = image_size
    total = 0.0
    fractions = np.linspace(0.04, 0.96, samples)[:, None]
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        points = start[None, :] * (1 - fractions) + end[None, :] * fractions
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        total += float(np.mean(distance[points[:, 1].astype(int),
                                        points[:, 0].astype(int)] <= SUPPORT_TOLERANCE_PX))
    return total / 4.0


def _interior_paint_fraction(quad: np.ndarray, distance: np.ndarray,
                             image_size: tuple[int, int]) -> float:
    """Share of the quadrilateral's interior that is closer than the tolerance."""
    height, width = image_size
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return 1.0
    return float(np.mean(distance[rows, columns] <= SUPPORT_TOLERANCE_PX))


def _score_parts(quad: np.ndarray, homography: np.ndarray, model: np.ndarray,
                 distance: np.ndarray, pixels_per_metre: float,
                 image_size: tuple[int, int]) -> tuple[float, float]:
    """Return ``(template_score, edge_score)`` for one quadrilateral.

    ``template_score`` is the mean, over the nine painted lines of the model, of
    the fraction of each line that lands on detected paint. Averaging per line
    rather than per pixel keeps the long sidelines from outvoting the short
    service lines: a candidate that squashes the court along its length can put
    every sideline on paint and still be wrong, and per-line scoring catches it.

    ``image_size`` is ``(height, width)``, as returned by ``image.shape[:2]``.
    """
    height, width = image_size
    warp = _model_to_image(homography, pixels_per_metre)
    if not np.all(np.isfinite(warp)):
        return 0.0, 0.0
    warped = cv2.warpPerspective(model, warp, (width, height), flags=cv2.INTER_NEAREST)
    rows, columns = np.nonzero(warped)
    if len(rows) < 40:
        return 0.0, 0.0
    label_values = warped[rows, columns].astype(np.int64)
    supported = (distance[rows, columns] <= SUPPORT_TOLERANCE_PX).astype(np.float64)
    totals = np.bincount(label_values, minlength=16)
    hits = np.bincount(label_values, weights=supported, minlength=16)
    per_line = []
    for index in range(1, len(court.scoring_segments()) + 1):
        if totals[index] < 12:
            continue
        per_line.append(hits[index] / totals[index])
    if not per_line:
        return 0.0, 0.0
    return float(np.mean(per_line)), _edge_support(quad, distance, image_size)


def _score_candidate(quad: np.ndarray, homography: np.ndarray, model: np.ndarray,
                     distance: np.ndarray, pixels_per_metre: float,
                     image_size: tuple[int, int]) -> float | None:
    if abs(np.linalg.det(homography)) < 1e-12:
        return None
    if _interior_paint_fraction(quad, distance, image_size) > MAX_INTERIOR_PAINT:
        # Painted markings cover a few per cent of a court. A frame whose
        # "court" is mostly classified as paint is noise, not a court.
        return None
    template_score, edge_score = _score_parts(quad, homography, model, distance,
                                              pixels_per_metre, image_size)
    if template_score <= 0.0:
        return None
    return 0.75 * template_score + 0.25 * edge_score


def _refine_quad(quad: np.ndarray, mask_points: np.ndarray,
                 tolerance: float = 3.5,
                 min_points: int = 25) -> np.ndarray | None:
    """Re-fit each edge through the paint pixels near it, then re-intersect."""
    if len(mask_points) < 4 * min_points:
        return None
    fitted: list[line_utils.Line] = []
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            return None
        direction = direction / length
        normal = np.array([-direction[1], direction[0]])
        offsets = (mask_points - start) @ normal
        along = (mask_points - start) @ direction
        selected = mask_points[(np.abs(offsets) <= tolerance)
                               & (along >= -0.02 * length)
                               & (along <= 1.02 * length)]
        if len(selected) < min_points:
            return None
        vx, vy, x0, y0 = cv2.fitLine(selected.astype(np.float32), cv2.DIST_HUBER,
                                     0, 0.01, 0.01).reshape(-1)
        theta, rho = line_utils.line_from_points((x0, y0), (x0 + vx, y0 + vy))
        fitted.append(line_utils.Line(theta=theta, rho=rho, support=float(len(selected))))

    corners = []
    for index in range(4):
        point = fitted[index - 1].intersect(fitted[index])
        if point is None:
            return None
        corners.append(point)
    refined = np.asarray(corners, dtype=np.float64)
    if not np.all(np.isfinite(refined)):
        return None
    if np.abs(refined - quad).max() > 0.25 * max(np.ptp(quad, axis=0)):
        # A refinement that moves a corner by more than a quarter of the court
        # extent is a mis-fit, not a correction.
        return None
    return refined
