"""Exposure metadata for a bracket.

The radiometric merge recovers scene radiance by dividing each frame's linear
value by that frame's exposure time. The division is only meaningful when the
times are the ones the camera actually used, because the ratio between two
frames' times sets the radiance ratio between them. This module reads the times
from the image files and, when they are absent, raises instead of guessing.

Resolution order for every frame
--------------------------------
1. ``ExposureTime`` (EXIF tag 33434), read from the primary IFD or from the
   Exif sub-IFD (0x8769), where cameras normally store it.
2. ``ShutterSpeedValue`` (EXIF tag 37377), an APEX value, as ``2 ** -Tv``.
3. An explicit time passed by the caller (``--exposures`` on the command line),
   which takes precedence over both.

If any frame resolves to nothing, :class:`MissingExposureMetadataError` is
raised and the message names the frames that need a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

EXIF_EXPOSURE_TIME = 33434
EXIF_SHUTTER_SPEED = 37377
EXIF_ISO = 34855
EXIF_SUB_IFD = 0x8769

# Two times closer than this relative distance are treated as the same exposure.
_DUPLICATE_RTOL = 1e-6


class ExposureError(ValueError):
    """Base class for exposure metadata problems."""


class MissingExposureMetadataError(ExposureError):
    """Raised when a frame has no usable exposure time and none was supplied.

    Parameters
    ----------
    missing:
        Paths of the frames whose exposure time could not be resolved.
    total:
        Number of frames in the bracket.
    """

    def __init__(self, missing: Sequence[str], total: int) -> None:
        self.missing = list(missing)
        self.total = int(total)
        listed = "\n".join(f"  - {Path(p).name}" for p in self.missing)
        if len(self.missing) == self.total:
            detail = "none of the frames carry a readable ExposureTime tag"
        else:
            detail = (
                f"{len(self.missing)} of {self.total} frames carry no readable "
                "ExposureTime tag, and a partial bracket cannot be mixed"
            )
        super().__init__(
            f"Cannot merge this bracket: {detail}.\n{listed}\n"
            "Exposure times are required for every frame. Either export the "
            "bracket with EXIF intact, or pass the times in the same order as "
            "the files, for example: --exposures 1/1000,1/250,1/60. "
            "Times are never estimated from image content."
        )


def parse_exposure(value) -> float:
    """Convert one exposure time to seconds.

    Accepts ``"1/500"``, ``"0.002"``, ``"2.5"``, a number, or a ``(num, den)``
    pair. Raises :class:`ExposureError` for anything that is not a positive,
    finite duration.
    """
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ExposureError(
                f"Exposure value {value!r} is not a (numerator, denominator) pair"
            )
        num, den = value
        if den in (0, 0.0):
            raise ExposureError(f"Exposure value {value!r} has a zero denominator")
        seconds = float(num) / float(den)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text.endswith("s"):
            text = text[:-1].strip()
        if not text:
            raise ExposureError("Empty exposure value")
        try:
            seconds = float(Fraction(text))
        except (ValueError, ZeroDivisionError) as exc:
            raise ExposureError(
                f"Cannot read exposure value {value!r}; use seconds such as 0.002 or a "
                "fraction such as 1/500"
            ) from exc
    else:
        try:
            seconds = float(value)
        except (TypeError, ValueError) as exc:
            raise ExposureError(f"Cannot read exposure value {value!r}") from exc

    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ExposureError(
            f"Exposure time must be a positive, finite number of seconds, got {value!r}"
        )
    return seconds


def _rational_to_float(value):
    """Convert an EXIF rational (tuple, IFDRational or number) to a float or None."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            return None
        try:
            num, den = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        if den == 0.0:
            return None
        return num / den
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            if float(value.denominator) == 0.0:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _open_exif(path):
    """Return the EXIF block of ``path``, or None when it cannot be opened."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.getexif()
    except Exception:
        return None


def _sub_ifd(exif):
    try:
        return exif.get_ifd(EXIF_SUB_IFD)
    except Exception:
        return None


def read_exif_exposure(path):
    """Return the exposure time in seconds recorded in ``path``, or ``None``.

    Both the primary IFD and the Exif sub-IFD are checked. A file that cannot be
    opened as an image also returns ``None``; the image loader reports an
    unreadable file with a clearer message.
    """
    exif = _open_exif(path)
    if exif is None:
        return None

    candidates = [exif.get(EXIF_EXPOSURE_TIME)]
    sub = _sub_ifd(exif)
    if sub is not None:
        candidates.append(sub.get(EXIF_EXPOSURE_TIME))
    for raw in candidates:
        seconds = _rational_to_float(raw)
        if seconds is not None and seconds > 0.0:
            return seconds

    speed = None
    if sub is not None:
        speed = _rational_to_float(sub.get(EXIF_SHUTTER_SPEED))
    if speed is None:
        speed = _rational_to_float(exif.get(EXIF_SHUTTER_SPEED))
    if speed is not None:
        # APEX shutter speed: Tv = -log2(t), so t = 2 ** -Tv.
        try:
            seconds = 2.0 ** (-speed)
        except OverflowError:
            return None
        if math.isfinite(seconds) and seconds > 0.0:
            return seconds
    return None


def read_exif_iso(path):
    """Return the ISO speed recorded in ``path``, or ``None``. Informational only."""
    exif = _open_exif(path)
    if exif is None:
        return None
    sources = [exif]
    sub = _sub_ifd(exif)
    if sub is not None:
        sources.append(sub)
    for source in sources:
        number = _rational_to_float(source.get(EXIF_ISO))
        if number is not None and number > 0:
            return int(round(number))
    return None


@dataclass(frozen=True)
class ExposureBracket:
    """The exposure times of a bracket, with where each time came from."""

    paths: tuple
    times: np.ndarray
    sources: tuple

    def __post_init__(self) -> None:
        if len(self.paths) != len(self.times) or len(self.paths) != len(self.sources):
            raise ExposureError("Exposure bracket fields have inconsistent lengths")

    @property
    def count(self) -> int:
        return len(self.paths)

    @property
    def ev_span(self) -> float:
        """Exposure range of the bracket in stops."""
        return float(np.log2(np.max(self.times) / np.min(self.times)))

    def as_dict(self) -> dict:
        return {
            "files": [Path(p).name for p in self.paths],
            "exposure_seconds": [float(t) for t in self.times],
            "exposure_source": list(self.sources),
            "ev_span": self.ev_span,
        }

    def describe(self) -> str:
        rows = []
        for path, time, source in zip(self.paths, self.times, self.sources):
            rows.append(
                "  {:<28} 1/{:<8.1f} ({:.6g} s)  {}".format(
                    Path(path).name, 1.0 / float(time), float(time), source
                )
            )
        return "\n".join(rows)


def resolve_exposures(paths, explicit=None) -> ExposureBracket:
    """Resolve one exposure time per frame, or raise.

    Parameters
    ----------
    paths:
        Image files of the bracket, in the order the merge should use.
    explicit:
        Optional times, in the same order as ``paths``. Any string form accepted
        by :func:`parse_exposure` works. When given, the times are used as-is and
        EXIF is not consulted.

    Raises
    ------
    ExposureError
        Wrong number of times, a non-positive or duplicated time.
    MissingExposureMetadataError
        One or more frames have no EXIF exposure time and no explicit times
        were supplied.
    """
    paths = [str(p) for p in paths]
    if len(paths) < 2:
        raise ExposureError(
            f"A radiometric merge needs at least two frames, got {len(paths)}"
        )

    if explicit is not None:
        values = list(explicit)
        if len(values) != len(paths):
            raise ExposureError(
                f"{len(values)} exposure times given for {len(paths)} images; "
                "give exactly one per image, in the same order"
            )
        times = np.array([parse_exposure(v) for v in values], dtype=np.float64)
        sources = tuple("explicit" for _ in paths)
    else:
        times = np.empty(len(paths), dtype=np.float64)
        sources_list = []
        missing = []
        for index, path in enumerate(paths):
            seconds = read_exif_exposure(path)
            if seconds is None:
                missing.append(path)
                times[index] = np.nan
            else:
                times[index] = seconds
                sources_list.append("exif")
        if missing:
            raise MissingExposureMetadataError(missing, len(paths))
        sources = tuple(sources_list)

    _validate_times(times)
    return ExposureBracket(paths=tuple(paths), times=times, sources=sources)


def _validate_times(times: np.ndarray) -> None:
    if not np.all(np.isfinite(times)):
        raise ExposureError("Exposure times must all be finite")
    if np.any(times <= 0.0):
        raise ExposureError("Exposure times must all be positive")
    ordered = np.sort(times)
    for first, second in zip(ordered[:-1], ordered[1:]):
        if abs(second - first) <= _DUPLICATE_RTOL * max(abs(second), abs(first)):
            raise ExposureError(
                f"Two frames share the exposure time {first:.6g} s. A merge needs "
                "distinct times; remove the duplicate frame or pass the correct times."
            )
