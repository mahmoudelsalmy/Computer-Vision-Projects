"""The original baseline, kept only so its error can be measured.

The first version of this project never read exposure times from the files. It
assigned 1/16, 1/4 and 1.0 seconds to a three-frame bracket and a geometric
spacing from 1/30 to 1/2 seconds otherwise, then merged with OpenCV's Debevec
implementation and Reinhard tone mapping at gamma 1.5.

Those numbers have nothing to do with the times the camera used, so the merge
divides each frame by the wrong number and the radiance ratio between frames is
wrong. This module reproduces that behaviour unchanged. The pipeline does not
use it; ``scripts/benchmark.py`` runs it as a comparison point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

INVENTED_TRIPLE = (1.0 / 16.0, 1.0 / 4.0, 1.0)
INVENTED_RANGE = (1.0 / 30.0, 1.0 / 2.0)
BASELINE_GAMMA = 1.5


def invented_exposure_times(count: int) -> np.ndarray:
    """The times the original script assigned to a bracket of ``count`` frames."""
    count = int(count)
    if count < 2:
        raise ValueError("a bracket needs at least two frames")
    if count == 3:
        return np.array(INVENTED_TRIPLE, dtype=np.float32)
    return np.geomspace(INVENTED_RANGE[0], INVENTED_RANGE[1], count).astype(np.float32)


@dataclass
class BaselineResult:
    """Radiance map and display image from the baseline path."""

    radiance: np.ndarray
    ldr: np.ndarray
    times: np.ndarray


def _quiet_opencv() -> None:
    """Silence OpenCV's own warnings so benchmark output stays readable."""
    import cv2

    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass


def _baseline_tonemap(radiance_rgb: np.ndarray) -> np.ndarray:
    """Reinhard tone mapping exactly as the original script did it, RGB in and out."""
    import cv2

    _quiet_opencv()

    hdr = np.ascontiguousarray(np.asarray(radiance_rgb, dtype=np.float32)[:, :, ::-1])
    tonemap = cv2.createTonemapReinhard(gamma=BASELINE_GAMMA)
    mapped = tonemap.process(hdr)
    mapped = np.nan_to_num(mapped, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(mapped * 255.0, 0.0, 255.0).astype(np.uint8)[:, :, ::-1]


def run_baseline(paths: Sequence[str]) -> BaselineResult:
    """Run the original algorithm on ``paths``: invented times, no linearisation."""
    import cv2

    _quiet_opencv()
    frames = []
    for path in paths:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError(f"cannot read {path}")
        frames.append(image)
    times = invented_exposure_times(len(frames))

    merge = cv2.createMergeDebevec()
    radiance_bgr = merge.process(frames, times=times.copy())
    ldr = _baseline_tonemap(radiance_bgr[:, :, ::-1])
    return BaselineResult(
        radiance=np.ascontiguousarray(radiance_bgr[:, :, ::-1]),
        ldr=ldr,
        times=times,
    )


def reference_image(radiance_rgb: np.ndarray) -> np.ndarray:
    """Tone map a reference radiance map with the baseline's own curve.

    Used to build the image the baseline output is compared against, so the
    comparison does not mix in the difference between two tone mappers.
    """
    return _baseline_tonemap(radiance_rgb)
