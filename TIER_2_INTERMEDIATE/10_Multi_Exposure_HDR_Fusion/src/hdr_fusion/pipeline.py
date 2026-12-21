"""End-to-end orchestration: image files in, radiance map and display image out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import tonemap as tonemap_module
from .exposure import ExposureBracket, resolve_exposures
from .io import load_images
from .merge import MergeResult, merge_bracket
from .metrics import clipping_fractions


@dataclass
class PipelineResult:
    """Everything one merge produced, plus the numbers worth reporting."""

    ldr: np.ndarray
    radiance: np.ndarray
    bracket: ExposureBracket
    merge: MergeResult
    tonemap_params: dict
    stats: dict

    def report(self) -> dict:
        payload = {
            "images": [str(p) for p in self.bracket.paths],
            "exposure": self.bracket.as_dict(),
            "tonemap": self.tonemap_params,
            "merge": self.merge.summary(),
            "clipping": self.stats["clipping"],
            "fallback_fraction": self.merge.fallback_fraction,
        }
        return payload


def fuse(codes: Sequence[np.ndarray], times: Sequence[float], method: str = "reinhard",
         **tonemap_kwargs) -> tuple:
    """Merge frames and tone map the result.

    Returns ``(radiance, ldr, merge_result, tonemap_params)``.
    """
    merged = merge_bracket(codes, times)
    params = tonemap_module.describe(method, **_tonemap_subset(tonemap_kwargs))
    display = tonemap_module.tone_map(merged.radiance, method=method, **tonemap_kwargs)
    return merged.radiance, display, merged, params


def _tonemap_subset(kwargs: dict) -> dict:
    allowed = {
        "key",
        "white",
        "white_percentile",
        "saturation",
        "gamma",
        "bias",
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


def run_pipeline(paths: Sequence[str], exposures: Sequence[object] | None = None,
                 method: str = "reinhard", **tonemap_kwargs) -> PipelineResult:
    """Run the full pipeline on image files.

    Parameters
    ----------
    paths:
        The bracket, in any order. Exposure times are read from EXIF unless
        ``exposures`` is given.
    exposures:
        Explicit exposure times in seconds, one per file, in the same order.
    method:
        Tone mapper: ``reinhard`` (default), ``log`` or ``linear``.
    **tonemap_kwargs:
        Forwarded to :func:`hdr_fusion.tonemap.tone_map`.

    Raises
    ------
    MissingExposureMetadataError
        A frame has no EXIF exposure time and none was supplied.
    ImageLoadError, ImageSizeMismatchError
        An input cannot be read, or the frames differ in size.
    """
    # The images are loaded first so an unreadable file or a size mismatch is
    # reported as such, rather than as missing exposure metadata.
    codes = load_images(list(paths))
    bracket = resolve_exposures(paths, explicit=exposures)

    merged = merge_bracket(codes, bracket.times)
    params = tonemap_module.describe(method, **_tonemap_subset(tonemap_kwargs))
    display = tonemap_module.tone_map(merged.radiance, method=method, **tonemap_kwargs)

    inputs = []
    for path, time, frame in zip(bracket.paths, bracket.times, codes):
        clipping = clipping_fractions(frame)
        clipping["file"] = str(path)
        clipping["exposure_seconds"] = float(time)
        inputs.append(clipping)
    stats = {
        "inputs": inputs,
        "clipping": {
            "inputs": inputs,
            "fused": clipping_fractions(display),
            "brightest_input": inputs[int(np.argmax(bracket.times))],
            "darkest_input": inputs[int(np.argmin(bracket.times))],
        },
        "shape": tuple(int(v) for v in display.shape),
    }
    return PipelineResult(
        ldr=display,
        radiance=merged.radiance,
        bracket=bracket,
        merge=merged,
        tonemap_params=params,
        stats=stats,
    )


def format_report(result: PipelineResult) -> str:
    """Human-readable summary of one run."""
    lines = []
    lines.append(f"Images ({result.bracket.count}):")
    lines.append(result.bracket.describe())
    lines.append(f"Bracket span: {result.bracket.ev_span:.2f} stops")
    lines.append(f"Output size: {result.stats['shape'][1]}x{result.stats['shape'][0]}")
    lines.append("")
    lines.append("Clipping (share of pixels, any channel):")
    lines.append("  frame                     highlights  shadows   exposure")
    for entry in result.stats["inputs"]:
        lines.append(
            "  {:<24}  {:>9.2f}%  {:>7.2f}%   {:.6g} s".format(
                _short(entry["file"]),
                100.0 * entry["clipped_high"],
                100.0 * entry["clipped_low"],
                entry["exposure_seconds"],
            )
        )
    fused = result.stats["clipping"]["fused"]
    lines.append(
        "  {:<24}  {:>9.2f}%  {:>7.2f}%   merged".format(
            "fused output", 100.0 * fused["clipped_high"], 100.0 * fused["clipped_low"]
        )
    )
    lines.append("")
    params = ", ".join(
        f"{k}={v}" for k, v in result.tonemap_params.items() if v is not None
    )
    lines.append(f"Tone mapping: {params}")
    lines.append(
        "Merge: {:.2f}% of channel values fell back to a single frame".format(
            100.0 * result.merge.fallback_fraction
        )
    )
    radiance = result.merge.summary()
    lines.append(
        "Radiance range: {:.2f} stops ({:.4g} to {:.4g})".format(
            radiance["radiance_range_stops"], radiance["radiance_min"], radiance["radiance_max"]
        )
    )
    return "\n".join(lines)


def _short(path: str, limit: int = 24) -> str:
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    return name if len(name) <= limit else name[: limit - 3] + "..."
