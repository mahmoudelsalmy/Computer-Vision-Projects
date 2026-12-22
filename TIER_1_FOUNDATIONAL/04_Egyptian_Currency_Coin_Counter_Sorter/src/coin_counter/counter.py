"""The counting pipeline and its annotation output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping

import cv2
import numpy as np

from .assignment import Assignment, assign_denomination
from .calibration import diameter_mm
from .config import Denomination
from .detection import DEFAULT_PARAMS, Circle, DetectionParams, detect_circles

ASSIGNED_COLOR = (0, 200, 0)
REJECTED_COLOR = (0, 0, 255)


@dataclass(frozen=True)
class DetectedCoin:
    """A detected circle with its measured size and denomination decision."""

    circle: Circle
    diameter_mm: float
    assignment: Assignment

    def as_dict(self) -> dict:
        return {
            "center": [self.circle.x, self.circle.y],
            "radius_px": self.circle.radius,
            "diameter_mm": round(self.diameter_mm, 2),
            **self.assignment.as_dict(),
        }


@dataclass(frozen=True)
class CountResult:
    """Result of one image: every detection plus the money total."""

    coins: List[DetectedCoin]
    total_value: float
    mm_per_pixel: float

    @property
    def detected(self) -> int:
        return len(self.coins)

    @property
    def accepted(self) -> int:
        return sum(1 for coin in self.coins if coin.assignment.accepted)

    @property
    def rejected(self) -> int:
        return self.detected - self.accepted

    def as_dict(self) -> dict:
        return {
            "count": self.accepted,
            "detected": self.detected,
            "unassigned": self.rejected,
            "total": round(self.total_value, 2),
            "mm_per_pixel": round(self.mm_per_pixel, 5),
            "coins": [coin.as_dict() for coin in self.coins],
        }


def count_coins(
    image: np.ndarray,
    mm_per_pixel: float,
    denominations: Mapping[str, Denomination],
    params: DetectionParams = DEFAULT_PARAMS,
) -> CountResult:
    """Detect coins, convert radii to millimetres and total the accepted value."""
    if mm_per_pixel <= 0:
        raise ValueError(f"mm_per_pixel must be positive, got {mm_per_pixel}")
    if not denominations:
        raise ValueError("no denominations configured")

    circles = detect_circles(image, params)
    coins: List[DetectedCoin] = []
    total = 0.0
    for circle in circles:
        measured = diameter_mm(circle.effective_radius, mm_per_pixel)
        assignment = assign_denomination(measured, denominations)
        if assignment.accepted:
            total += assignment.value
        coins.append(DetectedCoin(circle=circle, diameter_mm=measured, assignment=assignment))
    return CountResult(coins=coins, total_value=total, mm_per_pixel=mm_per_pixel)


def annotate(image: np.ndarray, result: CountResult, scale: float = 1.0) -> np.ndarray:
    """Draw every detection and a summary banner on a copy of the image."""
    output = image.copy()
    for coin in result.coins:
        color = ASSIGNED_COLOR if coin.assignment.accepted else REJECTED_COLOR
        cv2.circle(output, (coin.circle.x, coin.circle.y), coin.circle.radius, color, 2)
        if coin.assignment.accepted:
            text = f"{coin.assignment.label} {coin.diameter_mm:.1f}mm"
        else:
            text = f"? {coin.diameter_mm:.1f}mm"
        origin = (coin.circle.x - coin.circle.radius, coin.circle.y + coin.circle.radius + 14)
        _label(output, text, origin, color, scale)

    banner = (
        f"coins {result.accepted}/{result.detected}  total {result.total_value:.2f} EGP"
        f"  scale {result.mm_per_pixel:.3f} mm/px"
    )
    _label(output, banner, (10, 24), (255, 255, 255), scale, background=True)
    return output


def _label(
    image: np.ndarray,
    text: str,
    origin: tuple,
    color: tuple,
    scale: float = 1.0,
    background: bool = False,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = 0.45 * scale
    thickness = max(1, int(round(scale)))
    (width, height), baseline = cv2.getTextSize(text, font, size, thickness)
    x, y = int(origin[0]), int(origin[1])
    x = max(0, min(x, image.shape[1] - width - 4))
    y = max(height + 2, min(y, image.shape[0] - baseline - 2))
    if background:
        cv2.rectangle(
            image,
            (x - 3, y - height - 4),
            (x + width + 3, y + baseline + 2),
            (0, 0, 0),
            -1,
        )
    cv2.putText(image, text, (x, y), font, size, color, thickness, cv2.LINE_AA)
