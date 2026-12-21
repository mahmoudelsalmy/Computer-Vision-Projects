"""Loading and validation of the coin denomination configuration.

The configuration file maps a short label to the nominal diameter of one
circulating denomination. Diameters are the only physical fact the pipeline
uses, so the file is validated strictly: a malformed entry is an error rather
than a silently skipped denomination.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

DEFAULT_TOLERANCE_MM = 0.9


class ConfigError(ValueError):
    """Raised when a denomination configuration is missing or malformed."""


@dataclass(frozen=True)
class Denomination:
    """One coin denomination.

    Attributes:
        label: Short identifier used in output, e.g. ``"25piastres"``.
        value: Face value in EGP.
        diameter_mm: Nominal coin diameter in millimetres.
        tolerance_mm: Largest accepted deviation from ``diameter_mm``.
        name: Human readable name, if the configuration supplies one.
    """

    label: str
    value: float
    diameter_mm: float
    tolerance_mm: float = DEFAULT_TOLERANCE_MM
    name: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "name": self.name,
            "value": self.value,
            "diameter_mm": self.diameter_mm,
            "tolerance_mm": self.tolerance_mm,
        }


def _number(entry: Mapping[str, Any], key: str, label: str) -> float:
    if key not in entry:
        raise ConfigError(f"denomination {label!r} is missing required field {key!r}")
    raw = entry[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError(f"denomination {label!r} field {key!r} must be a number, got {raw!r}")
    return float(raw)


def parse_denominations(data: Any) -> Dict[str, Denomination]:
    """Validate a decoded configuration object and return the denominations.

    Keys starting with an underscore are reserved for metadata and ignored.
    """
    if not isinstance(data, Mapping):
        raise ConfigError("configuration root must be a JSON object of denominations")

    denominations: Dict[str, Denomination] = {}
    for label, entry in data.items():
        if label.startswith("_"):
            continue
        if not isinstance(entry, Mapping):
            raise ConfigError(f"denomination {label!r} must be a JSON object")
        value = _number(entry, "value", label)
        diameter = _number(entry, "diameter_mm", label)
        tolerance = entry.get("tolerance_mm", DEFAULT_TOLERANCE_MM)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise ConfigError(f"denomination {label!r} field 'tolerance_mm' must be a number")
        tolerance = float(tolerance)

        if value <= 0:
            raise ConfigError(f"denomination {label!r} value must be positive, got {value}")
        if diameter <= 0:
            raise ConfigError(f"denomination {label!r} diameter_mm must be positive, got {diameter}")
        if tolerance < 0:
            raise ConfigError(f"denomination {label!r} tolerance_mm must not be negative, got {tolerance}")

        name = entry.get("name", "")
        if not isinstance(name, str):
            raise ConfigError(f"denomination {label!r} field 'name' must be a string")
        denominations[label] = Denomination(
            label=label,
            value=value,
            diameter_mm=diameter,
            tolerance_mm=tolerance,
            name=name,
        )

    if not denominations:
        raise ConfigError("configuration contains no denominations")

    labels = sorted(denominations)
    for left, right in zip(labels, labels[1:]):
        gap = abs(denominations[left].diameter_mm - denominations[right].diameter_mm)
        widest = max(denominations[left].tolerance_mm, denominations[right].tolerance_mm)
        if gap == 0:
            raise ConfigError(
                f"denominations {left!r} and {right!r} share a diameter; "
                "diameter alone cannot separate them"
            )
        if widest * 2 > gap:
            raise ConfigError(
                f"tolerance of {left!r}/{right!r} ({widest} mm) exceeds half their "
                f"diameter gap ({gap} mm); a measured coin could satisfy both"
            )
    return denominations


def load_denominations(path: str | Path) -> Dict[str, Denomination]:
    """Read and validate a denomination configuration file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"denomination configuration not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read denomination configuration {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"denomination configuration {path} is not valid JSON: {exc}") from exc
    return parse_denominations(data)
