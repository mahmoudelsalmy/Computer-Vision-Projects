"""Tone mapping from a linear radiance map to a displayable 8-bit image.

Three mappers are available. ``reinhard`` is the default because it is stable
across scenes and needs no tuning beyond a middle-grey key.

``reinhard`` (default)
    Global Reinhard, extended with a white point::

        Ls = key / geometric_mean(L) * L
        Ld = Ls * (1 + Ls / Lw^2) / (1 + Ls)

    where ``Lw`` is the ``white_percentile`` percentile of ``Ls`` unless a white
    point is given. ``key`` sets where middle grey lands; ``white`` sets which
    luminance is pushed to display white.

``log``
    Adaptive logarithmic mapping::

        Ld = log10(1 + bias * L) / log10(1 + bias * Lmax)

    with ``bias`` controlling how hard the shadows are lifted.

``linear``
    No compression: a single gain chosen so the ``white_percentile`` percentile
    maps to white. Useful as a control, and it clips exactly like a camera JPEG.

Colour is preserved by keeping each pixel's chromaticity and replacing only its
luminance. ``saturation`` interpolates between that (1.0) and a fully desaturated
grey render (0.0); values above 1.0 exaggerate colour. The result is encoded with
``gamma`` (a plain power function, 2.2 by default) and quantised to 8 bits.
"""

from __future__ import annotations

import numpy as np

from .io import luminance

TONE_MAPPERS = ("reinhard", "log", "linear")
DEFAULT_TONEMAP = "reinhard"
DEFAULT_KEY = 0.18
DEFAULT_WHITE_PERCENTILE = 99.9
DEFAULT_SATURATION = 1.0
DEFAULT_GAMMA = 2.2
DEFAULT_BIAS = 5.0
_EPS = 1e-10


def _validate(method, key, white, white_percentile, saturation, gamma, bias) -> None:
    if method not in TONE_MAPPERS:
        raise ValueError(
            f"unknown tone mapper {method!r}; choose from {', '.join(TONE_MAPPERS)}"
        )
    if not np.isfinite(key) or key <= 0:
        raise ValueError("key must be a positive number")
    if white is not None and (not np.isfinite(white) or white <= 0):
        raise ValueError("white must be a positive number of radiance units, or None")
    if not 0.0 <= white_percentile <= 100.0:
        raise ValueError("white_percentile must lie in [0, 100]")
    if not np.isfinite(saturation) or saturation < 0:
        raise ValueError("saturation must be zero or positive")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive")
    if not np.isfinite(bias) or bias <= 0:
        raise ValueError("bias must be positive")


def tone_map_float(radiance: np.ndarray, method: str = DEFAULT_TONEMAP, key: float = DEFAULT_KEY,
                   white=None, white_percentile: float = DEFAULT_WHITE_PERCENTILE,
                   saturation: float = DEFAULT_SATURATION, gamma: float = DEFAULT_GAMMA,
                   bias: float = DEFAULT_BIAS) -> np.ndarray:
    """Tone map a linear radiance map to display-referred ``float32`` in ``[0, 1]``."""
    _validate(method, key, white, white_percentile, saturation, gamma, bias)
    radiance = np.asarray(radiance, dtype=np.float32)
    if radiance.ndim != 3 or radiance.shape[2] != 3:
        raise ValueError("tone_map expects an (H, W, 3) radiance map")
    if not np.all(np.isfinite(radiance)):
        raise ValueError("radiance map contains non-finite values")

    radiance = np.maximum(radiance, 0.0)
    light = luminance(radiance)
    positive = light[light > 0.0]
    geometric_mean = float(np.exp(np.mean(np.log(positive)))) if positive.size else 1.0
    if not np.isfinite(geometric_mean) or geometric_mean <= 0.0:
        geometric_mean = 1.0

    if method == "reinhard":
        scaled = (key / geometric_mean) * light
        white_level = white
        if white_level is None:
            white_level = float(np.percentile(scaled, white_percentile))
        if not np.isfinite(white_level) or white_level <= 0.0:
            white_level = max(float(np.max(scaled)), _EPS)
        mapped = scaled * (1.0 + scaled / white_level ** 2) / (1.0 + scaled)
        ratio = np.where(light > 0.0, mapped / np.maximum(light, _EPS), 0.0)
    elif method == "log":
        peak = float(np.max(light))
        if not np.isfinite(peak) or peak <= 0.0:
            peak = _EPS
        mapped = np.log10(1.0 + bias * light) / np.log10(1.0 + bias * peak)
        ratio = np.where(light > 0.0, mapped / np.maximum(light, _EPS), 0.0)
    else:  # linear
        reference = float(np.percentile(light, white_percentile))
        if not np.isfinite(reference) or reference <= 0.0:
            reference = max(float(np.max(light)), _EPS)
        mapped = light / reference
        ratio = np.full_like(light, 1.0 / reference, dtype=np.float32)

    display = radiance * ratio[:, :, None]

    if saturation != 1.0:
        target = np.maximum(mapped, 0.0)[:, :, None]
        base = np.maximum(display, 0.0)
        display = np.power(np.maximum(target, _EPS), 1.0 - saturation) * np.power(
            np.maximum(base, _EPS), saturation
        )
        display = np.where(target > 0.0, display, 0.0)

    display = np.clip(display, 0.0, 1.0)
    encoded = np.power(display, 1.0 / gamma)
    return np.clip(encoded, 0.0, 1.0).astype(np.float32)


def tone_map(radiance: np.ndarray, method: str = DEFAULT_TONEMAP, key: float = DEFAULT_KEY,
             white=None, white_percentile: float = DEFAULT_WHITE_PERCENTILE,
             saturation: float = DEFAULT_SATURATION, gamma: float = DEFAULT_GAMMA,
             bias: float = DEFAULT_BIAS) -> np.ndarray:
    """Tone map a radiance map to an ``uint8`` RGB image."""
    display = tone_map_float(
        radiance,
        method=method,
        key=key,
        white=white,
        white_percentile=white_percentile,
        saturation=saturation,
        gamma=gamma,
        bias=bias,
    )
    return np.clip(np.rint(display * 255.0), 0, 255).astype(np.uint8)


def describe(method: str = DEFAULT_TONEMAP, key: float = DEFAULT_KEY, white=None,
             white_percentile: float = DEFAULT_WHITE_PERCENTILE,
             saturation: float = DEFAULT_SATURATION, gamma: float = DEFAULT_GAMMA,
             bias: float = DEFAULT_BIAS) -> dict:
    """Return the tone-mapping parameters as a plain dictionary for reporting."""
    params = {
        "tonemap": method,
        "gamma": float(gamma),
        "saturation": float(saturation),
    }
    if method == "reinhard":
        params["key"] = float(key)
        params["white"] = None if white is None else float(white)
        params["white_percentile"] = float(white_percentile)
    elif method == "log":
        params["bias"] = float(bias)
    else:
        params["white_percentile"] = float(white_percentile)
    return params
