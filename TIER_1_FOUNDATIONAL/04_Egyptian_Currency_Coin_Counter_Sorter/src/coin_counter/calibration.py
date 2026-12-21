"""Scale calibration: converting pixel diameters to millimetres.

Detection works in pixels; denominations are defined in millimetres. The bridge
is a single scale factor. It is measured from a reference object of known size
in the same image (a ruler, a printed marker, or a coin of known diameter), or
supplied directly when the camera height and focal length are fixed.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def mm_per_pixel_from_reference(pixel_diameter: float, real_diameter_mm: float) -> float:
    """Return the scale factor from one reference object's pixel and real size."""
    if pixel_diameter <= 0:
        raise ValueError(f"reference pixel diameter must be positive, got {pixel_diameter}")
    if real_diameter_mm <= 0:
        raise ValueError(f"reference real diameter must be positive, got {real_diameter_mm}")
    return float(real_diameter_mm) / float(pixel_diameter)


def mm_per_pixel_from_references(pairs: Iterable[Sequence[float]]) -> float:
    """Return the least squares scale factor over several reference measurements.

    ``pairs`` holds ``(pixel_diameter, real_diameter_mm)`` couples. Using several
    references reduces the effect of a single mis-measured object.
    """
    pairs = [(float(px), float(mm)) for px, mm in pairs]
    if not pairs:
        raise ValueError("at least one reference measurement is required")
    for px, mm in pairs:
        if px <= 0 or mm <= 0:
            raise ValueError(f"reference sizes must be positive, got ({px}, {mm})")
    numerator = sum(px * mm for px, mm in pairs)
    denominator = sum(px * px for px, _ in pairs)
    return numerator / denominator


def diameter_mm(radius_px: float, mm_per_px: float) -> float:
    """Convert a radius in pixels to a diameter in millimetres."""
    if radius_px < 0:
        raise ValueError(f"radius must not be negative, got {radius_px}")
    if mm_per_px <= 0:
        raise ValueError(f"mm_per_px must be positive, got {mm_per_px}")
    return 2.0 * float(radius_px) * float(mm_per_px)
