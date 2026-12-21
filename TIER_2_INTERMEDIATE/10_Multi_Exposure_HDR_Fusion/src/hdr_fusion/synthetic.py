"""Synthetic ground-truth scenes and a camera model.

A benchmark needs a reference that is exact. Real brackets have no ground truth:
the scene radiance that produced them is unknown, so any error figure is an
estimate. This module builds a scene as a radiance map, renders an exposure
bracket from it through a known camera response with clipping and sensor noise,
and keeps the radiance map as the reference for measuring the merge.

Camera model
------------
The default response is the sRGB opto-electronic transfer function, which is the
curve a JPEG carries::

    y = srgb_oetf(radiance * exposure_time)

The pipeline decodes with the same curve, so the main benchmark measures the
merge and not the difference between two response assumptions. A second response,
``deviant`` (gamma 2.4 with a 1% black level), is provided so the cost of that
assumption can be measured: the benchmark reports what happens when the camera
is not sRGB and the pipeline still assumes it is.

Noise is Poisson-Gaussian in the code domain, ``sigma = sqrt(0.35 * y + 0.8**2)``,
so dark pixels are noisier than bright ones, as on a real sensor. Values are
then quantised to 8 bits, and saturation and black clipping are hard limits.

The scene
---------
A desert in harsh sun: a bright hazy sky, a small sun disc that no exposure in a
normal bracket can hold, sunlit sand with dune shading and texture, a deep
shadow cast by a dune, and dark rocks. Radiance spans roughly 15 stops, which is
the regime this project is about.
"""

from __future__ import annotations

import numpy as np

RESPONSE_SRGB = "srgb"
RESPONSE_DEVIANT = "deviant"
RESPONSES = (RESPONSE_SRGB, RESPONSE_DEVIANT)
DEVIANT_GAMMA = 2.4
DEVIANT_BLACK = 0.01
SHOT_NOISE_GAIN = 0.35
READ_NOISE_CODES = 0.8
MIN_RADIANCE = 0.02
MAX_RADIANCE = 4000.0


def _srgb_oetf(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def true_crf(exposure: np.ndarray, response: str = RESPONSE_SRGB) -> np.ndarray:
    """Normalised code (0-1) of a normalised exposure, for the synthetic camera."""
    exposure = np.clip(np.asarray(exposure, dtype=np.float64), 0.0, 1.0)
    if response == RESPONSE_SRGB:
        return np.clip(_srgb_oetf(exposure), 0.0, 1.0)
    if response == RESPONSE_DEVIANT:
        return np.clip(
            DEVIANT_BLACK + (1.0 - DEVIANT_BLACK) * np.power(exposure, 1.0 / DEVIANT_GAMMA),
            0.0,
            1.0,
        )
    raise ValueError(f"unknown camera response {response!r}; choose from {', '.join(RESPONSES)}")


def true_crf_inverse(code: np.ndarray, response: str = RESPONSE_SRGB) -> np.ndarray:
    """Inverse of :func:`true_crf`: normalised exposure for a normalised code."""
    code = np.clip(np.asarray(code, dtype=np.float64), 0.0, 1.0)
    if response == RESPONSE_SRGB:
        return np.where(
            code <= 0.04045,
            code / 12.92,
            np.power((code + 0.055) / 1.055, 2.4),
        )
    if response == RESPONSE_DEVIANT:
        return np.power(
            np.clip((code - DEVIANT_BLACK) / (1.0 - DEVIANT_BLACK), 0.0, 1.0), DEVIANT_GAMMA
        )
    raise ValueError(f"unknown camera response {response!r}; choose from {', '.join(RESPONSES)}")


def _smooth_field(rng: np.random.Generator, height: int, width: int, cells: int) -> np.ndarray:
    """A smooth random field in ``[0, 1]`` from an upsampled low-resolution grid."""
    import cv2

    low_h = max(2, int(cells))
    low_w = max(2, int(round(cells * width / max(height, 1))))
    grid = rng.random((low_h, low_w)).astype(np.float32)
    field = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
    field -= float(field.min())
    peak = float(field.max())
    if peak > 0:
        field /= peak
    return field.astype(np.float64)


def _ellipse(u: np.ndarray, v: np.ndarray, centre_u: float, centre_v: float,
             radius_u: float, radius_v: float) -> np.ndarray:
    """Soft-edged ellipse coverage in ``[0, 1]``."""
    distance = ((u - centre_u) / radius_u) ** 2 + ((v - centre_v) / radius_v) ** 2
    return 1.0 / (1.0 + np.exp(np.clip((distance - 1.0) * 12.0, -60.0, 60.0)))


def _ridge_profile(rng: np.random.Generator, width: int, base: float, amplitude: float) -> np.ndarray:
    """A smooth one-dimensional skyline: the silhouette of distant dunes."""
    u = np.linspace(0.0, 1.0, int(width))
    profile = np.zeros_like(u)
    for harmonic in range(1, 5):
        profile += rng.uniform(0.4, 1.0) / harmonic * np.sin(
            2.0 * np.pi * (harmonic * u * rng.uniform(0.8, 1.4) + rng.uniform(0.0, 1.0))
        )
    peak = float(np.max(np.abs(profile)))
    if peak > 0:
        profile /= peak
    return base + amplitude * profile


def synthetic_scene(rng: np.random.Generator, height: int = 240, width: int = 320) -> np.ndarray:
    """Generate one ground-truth radiance map, ``(H, W, 3)`` float32.

    Units are chosen so that a frame's normalised exposure is ``radiance * time``.
    """
    height = int(height)
    width = int(width)
    ones = np.ones((height, width), dtype=np.float64)
    v = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None] * ones
    u = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :] * ones
    aspect = width / float(height)

    skyline = _ridge_profile(rng, width, float(rng.uniform(0.50, 0.62)),
                             float(rng.uniform(0.03, 0.07)))[None, :] * ones
    sun_u = float(rng.uniform(0.10, 0.90))
    sun_v = float(rng.uniform(0.06, 0.40))
    sun_sigma = float(rng.uniform(0.008, 0.016))
    sun_peak = float(10.0 ** rng.uniform(3.2, 3.6))
    sky_level = float(10.0 ** rng.uniform(1.8, 2.4))
    ground_level = float(10.0 ** rng.uniform(1.2, 1.7))
    shadow_factor = float(10.0 ** rng.uniform(-2.2, -1.4))

    # Sky: darker at the zenith, hazy near the horizon, with the sun and its glow.
    sky_fraction = np.clip(v / np.maximum(skyline, 0.1), 0.0, 1.0)
    sky = sky_level * (0.30 + 0.85 * sky_fraction ** 1.6)
    haze = sky_level * 0.45 * np.exp(-((v - skyline) / 0.08) ** 2)
    sky = sky + haze
    distance = ((u - sun_u) * aspect) ** 2 + (v - sun_v) ** 2
    disc = np.exp(-distance / (2.0 * sun_sigma ** 2))
    glow = np.exp(-distance / (2.0 * (5.0 * sun_sigma) ** 2))
    sky = sky + sun_peak * disc + 0.07 * sun_peak * glow

    # Sand: three texture octaves, dune ridges, wind ripples, sun-side falloff.
    texture = (
        0.45 * _smooth_field(rng, height, width, 16)
        + 0.35 * _smooth_field(rng, height, width, 64)
        + 0.20 * _smooth_field(rng, height, width, 170)
    )
    ridges = 0.55 + 0.45 * np.sin(
        2.0 * np.pi * (rng.uniform(1.2, 2.4) * v + rng.uniform(0.1, 0.5) * u)
        + 2.0 * np.pi * _smooth_field(rng, height, width, 7)
    )
    ripples = 0.90 + 0.10 * np.sin(
        2.0 * np.pi * (rng.uniform(20.0, 40.0) * v + rng.uniform(8.0, 18.0) * u)
    )
    sand = ground_level * (0.35 + 1.45 * texture) * ridges * ripples
    sand *= 1.0 + 0.9 * np.exp(-((u - sun_u) ** 2) / 0.30)

    # A dune casts an elongated shadow across part of the ground.
    shadow = _ellipse(
        u,
        v,
        float(rng.uniform(0.15, 0.85)),
        float(rng.uniform(0.70, 0.95)),
        float(rng.uniform(0.10, 0.24)),
        float(rng.uniform(0.08, 0.20)),
    )
    sand = sand * (1.0 - (1.0 - shadow_factor) * shadow)

    # Rocks on the ground, each with a lit face and a dark side.
    rock_mask = np.zeros_like(sand)
    for _ in range(int(rng.integers(9, 17))):
        rock_mask = np.maximum(
            rock_mask,
            _ellipse(
                u,
                v,
                float(rng.uniform(0.03, 0.97)),
                float(rng.uniform(0.62, 0.99)),
                float(rng.uniform(0.010, 0.045)),
                float(rng.uniform(0.010, 0.050)),
            )
            * float(rng.uniform(0.45, 0.92)),
        )
    lit_side = np.clip(1.0 + 1.8 * (sun_u - u), 0.2, 2.4)
    sand = sand * (1.0 - rock_mask) + sand * rock_mask * 0.30 * lit_side

    is_sky = (v < skyline).astype(np.float64)
    luminance_map = is_sky * sky + (1.0 - is_sky) * sand

    sky_tint = np.array([0.80, 0.92, 1.12], dtype=np.float64)
    sand_tint = np.array([1.10, 0.92, 0.72], dtype=np.float64)
    shade_tint = np.array([0.68, 0.82, 1.10], dtype=np.float64)
    shade_mix = np.clip(np.maximum(shadow, rock_mask * 0.35) * (1.0 - is_sky), 0.0, 1.0)
    ground_tint = sand_tint[None, None, :] * (1.0 - shade_mix[:, :, None]) + (
        shade_tint[None, None, :] * shade_mix[:, :, None]
    )
    tint = (
        is_sky[:, :, None] * sky_tint[None, None, :]
        + (1.0 - is_sky[:, :, None]) * ground_tint
    )

    radiance = luminance_map[:, :, None] * tint
    speckle = np.exp(rng.normal(0.0, 0.06, size=(height, width, 3)))
    radiance = np.clip(radiance * speckle, MIN_RADIANCE, MAX_RADIANCE)
    return radiance.astype(np.float32)


def bracket_times(rng: np.random.Generator, radiance: np.ndarray, count: int | None = None,
                  step: float | None = None) -> np.ndarray:
    """Exposure times for a bracket, ascending, chosen the way a photographer would.

    The middle frame meters the scene median to about 18% of the sensor's range,
    and the frames are spaced by roughly two to three stops. That leaves the
    brightest frame clipping the sunlit sand and the darkest frame crushing the
    shadow, which is the situation a merge has to fix.
    """
    from .io import luminance

    light = luminance(np.asarray(radiance, dtype=np.float32))
    median = float(np.median(light[light > 0]))
    if not np.isfinite(median) or median <= 0:
        median = 1.0
    count = int(rng.integers(3, 6)) if count is None else int(count)
    step = float(rng.uniform(1.5, 3.0)) if step is None else float(step)
    middle = 0.18 / median * float(rng.uniform(0.85, 1.2))
    exponents = (np.arange(count, dtype=np.float64) - (count - 1) / 2.0) * step
    return np.sort(middle * np.power(2.0, exponents))


def render_frame(radiance: np.ndarray, exposure_time: float,
                 rng: np.random.Generator | None = None, noise: bool = True,
                 response: str = RESPONSE_SRGB) -> np.ndarray:
    """Render one 8-bit sRGB frame of ``radiance`` at ``exposure_time`` seconds."""
    radiance = np.asarray(radiance, dtype=np.float64)
    if radiance.ndim != 3 or radiance.shape[2] != 3:
        raise ValueError("render_frame expects an (H, W, 3) radiance map")
    if not np.isfinite(exposure_time) or exposure_time <= 0:
        raise ValueError("exposure_time must be positive")

    exposure = np.clip(radiance * float(exposure_time), 0.0, 1.0)
    codes = 255.0 * true_crf(exposure, response=response)

    if noise and rng is not None:
        sigma = np.sqrt(SHOT_NOISE_GAIN * np.clip(codes, 0.0, None) + READ_NOISE_CODES ** 2)
        codes = codes + rng.normal(0.0, 1.0, size=codes.shape) * sigma

    return np.clip(np.rint(codes), 0.0, 255.0).astype(np.uint8)


def render_bracket(radiance: np.ndarray, times: np.ndarray,
                   rng: np.random.Generator | None = None, noise: bool = True,
                   response: str = RESPONSE_SRGB) -> list:
    """Render every frame of a bracket from one radiance map."""
    return [
        render_frame(radiance, float(t), rng=rng, noise=noise, response=response)
        for t in np.asarray(times)
    ]


def _as_rational(value: float) -> tuple:
    """Approximate a float as an integer rational with a 1/1e6 denominator."""
    denominator = 1_000_000
    numerator = int(round(value * denominator))
    while numerator > 0 and numerator % 10 == 0 and denominator % 10 == 0:
        numerator //= 10
        denominator //= 10
    return numerator, denominator


def write_jpeg_with_exif(path, rgb: np.ndarray, exposure_time: float, iso: int = 100,
                         quality: int = 94, sub_ifd: bool = True) -> None:
    """Write an 8-bit RGB frame as JPEG with an ``ExposureTime`` tag.

    ``sub_ifd=True`` writes the tag where cameras put it, in the Exif sub-IFD;
    ``False`` writes it in the primary IFD, which some tools do. The reader
    accepts both.
    """
    from PIL import Image

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    exif = Image.Exif()
    numerator, denominator = _as_rational(float(exposure_time))
    if sub_ifd:
        block = exif.get_ifd(0x8769)
        block[33434] = (numerator, denominator)
        block[34855] = int(iso)
    else:
        exif[33434] = (numerator, denominator)
        exif[34855] = int(iso)
    image.save(str(path), exif=exif, quality=int(quality))


def scene_range_stops(radiance: np.ndarray, low: float = 0.5, high: float = 99.5) -> float:
    """Scene dynamic range in stops, as a percentile ratio of luminance."""
    from .io import luminance

    light = luminance(np.asarray(radiance, dtype=np.float32)).astype(np.float64)
    light = light[light > 0]
    if light.size < 32:
        return float("nan")
    return float(np.log2(np.percentile(light, high) / np.percentile(light, low)))
