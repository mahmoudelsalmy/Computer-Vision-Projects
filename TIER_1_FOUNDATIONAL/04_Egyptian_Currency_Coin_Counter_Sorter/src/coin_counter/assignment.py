"""Denomination assignment from a measured diameter.

Each measured diameter is compared with the nominal diameter of every configured
denomination. The nearest one wins, and it is accepted only when the deviation
is within that denomination's tolerance. Otherwise the coin is reported as
unassigned, which keeps a total from silently absorbing an unknown object.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional

from .config import Denomination


@dataclass(frozen=True)
class Assignment:
    """Outcome of assigning a measured diameter to a denomination."""

    label: Optional[str]
    value: float
    nominal_mm: Optional[float]
    error_mm: Optional[float]
    tolerance_mm: Optional[float]
    accepted: bool

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "value": self.value,
            "nominal_mm": self.nominal_mm,
            "error_mm": None if self.error_mm is None else round(self.error_mm, 3),
            "tolerance_mm": self.tolerance_mm,
            "accepted": self.accepted,
        }


def assign_denomination(
    measured_mm: float,
    denominations: Mapping[str, Denomination],
) -> Assignment:
    """Assign a measured diameter to the nearest denomination within tolerance.

    Ties are broken by face value so the result is deterministic.
    """
    if not denominations:
        raise ValueError("no denominations to assign against")
    if not math.isfinite(float(measured_mm)) or measured_mm <= 0:
        raise ValueError(f"measured diameter must be finite and positive, got {measured_mm}")

    best = min(
        denominations.values(),
        key=lambda d: (abs(d.diameter_mm - measured_mm), d.value),
    )
    error = abs(best.diameter_mm - measured_mm)
    accepted = error <= best.tolerance_mm
    if not accepted:
        return Assignment(
            label=None,
            value=0.0,
            nominal_mm=best.diameter_mm,
            error_mm=error,
            tolerance_mm=best.tolerance_mm,
            accepted=False,
        )
    return Assignment(
        label=best.label,
        value=best.value,
        nominal_mm=best.diameter_mm,
        error_mm=error,
        tolerance_mm=best.tolerance_mm,
        accepted=True,
    )
