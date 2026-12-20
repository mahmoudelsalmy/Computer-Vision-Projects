"""Point annotations <-> density maps.

A density map is a non-negative 2-D array whose integral equals the number of
annotated people. Each head annotation is rendered as a normalised Gaussian, so
summing the map gives a count and the map itself shows where the model believes
people are.

Conventions used throughout this project:

* Points are ``(x, y)`` pairs in pixel coordinates of the image they belong to,
  with ``x`` the column index.
* A density map is built on the grid it will be compared against. When the
  model predicts at stride ``s`` (one output cell per ``s x s`` input pixels),
  the target is built directly on that coarser grid with the points divided by
  ``s`` and the Gaussian sigma divided by ``s``. The sum of the target then
  still equals the number of people, and no resampling is needed.
* Density mass that falls outside the map is clipped. A head very close to the
  border therefore contributes less than 1.0 to the integral, which is why
  counts on small crops are slightly lower than the count of the full image.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SIGMA = 4.0
MAX_SIGMA = 25.0
MIN_SIGMA = 1.0


def gaussian_kernel(sigma: float, truncate: float = 4.0) -> tuple[np.ndarray, int]:
    """Return a normalised 2-D Gaussian and its radius in pixels."""
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    radius = max(1, int(round(truncate * sigma)))
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis)
    kernel = np.exp(-(gx ** 2 + gy ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel.astype(np.float32), radius


def points_to_density_map(
    points,
    height: int,
    width: int,
    sigma=DEFAULT_SIGMA,
) -> np.ndarray:
    """Render annotated points as a density map of shape ``(height, width)``.

    ``sigma`` is either a scalar or one value per point (see
    :func:`adaptive_sigma`). The integral of the returned map equals the number
    of points that fall inside the map, up to clipping at the borders.
    """
    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"map size must be positive, got {height}x{width}")

    pts = np.asarray(points, dtype=np.float64)
    pts = pts.reshape(-1, 2) if pts.size else np.zeros((0, 2), dtype=np.float64)

    density = np.zeros((height, width), dtype=np.float32)
    if pts.shape[0] == 0:
        return density

    if np.isscalar(sigma):
        sigmas = np.full(pts.shape[0], float(sigma), dtype=np.float64)
    else:
        sigmas = np.asarray(sigma, dtype=np.float64).reshape(-1)
        if sigmas.shape[0] != pts.shape[0]:
            raise ValueError(
                f"sigma has {sigmas.shape[0]} values for {pts.shape[0]} points"
            )

    for (x, y), point_sigma in zip(pts, sigmas):
        if not (0.0 <= x < width and 0.0 <= y < height):
            continue
        kernel, radius = gaussian_kernel(point_sigma)
        cx, cy = int(round(x)), int(round(y))
        x0, y0 = cx - radius, cy - radius
        x1, y1 = cx + radius + 1, cy + radius + 1

        kx0, ky0 = max(0, -x0), max(0, -y0)
        kx1 = kernel.shape[1] - max(0, x1 - width)
        ky1 = kernel.shape[0] - max(0, y1 - height)
        if kx1 <= kx0 or ky1 <= ky0:
            continue

        density[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] += kernel[
            ky0:ky1, kx0:kx1
        ]

    return density


def adaptive_sigma(
    points,
    k: int = 3,
    beta: float = 0.3,
    default: float = DEFAULT_SIGMA,
    min_sigma: float = MIN_SIGMA,
    max_sigma: float = MAX_SIGMA,
) -> np.ndarray:
    """Per-point sigma from the mean distance to the ``k`` nearest neighbours.

    Dense regions get small kernels and isolated people get large ones, which
    keeps the rendered map roughly proportional to apparent head size. Images
    with too few points to estimate a spacing fall back to ``default``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    if pts.shape[0] < k + 1:
        return np.full(pts.shape[0], float(default), dtype=np.float64)

    from scipy.spatial import cKDTree

    distances, _ = cKDTree(pts).query(pts, k=k + 1)
    mean_distance = distances[:, 1:].mean(axis=1)
    return np.clip(beta * mean_distance, min_sigma, max_sigma)


def integrate_count(density_map) -> float:
    """Number of people represented by a density map."""
    return float(np.sum(np.asarray(density_map, dtype=np.float64)))


def downsample_density(density_map, factor: int) -> np.ndarray:
    """Block-sum a density map by ``factor``, preserving its integral."""
    factor = int(factor)
    if factor <= 1:
        return np.asarray(density_map, dtype=np.float32)
    density = np.asarray(density_map, dtype=np.float32)
    h, w = density.shape
    pad_h, pad_w = (-h) % factor, (-w) % factor
    if pad_h or pad_w:
        density = np.pad(density, ((0, pad_h), (0, pad_w)))
    padded_h, padded_w = density.shape
    return density.reshape(
        padded_h // factor, factor, padded_w // factor, factor
    ).sum(axis=(1, 3)).astype(np.float32)


def upsample_density(density_map, height: int, width: int) -> np.ndarray:
    """Resample a density map to ``(height, width)``, preserving its integral.

    Used only for display; counts are always taken from the native grid.
    """
    import cv2

    density = np.asarray(density_map, dtype=np.float32)
    if density.shape == (height, width):
        return density
    # Linear interpolation keeps the value of each cell, which multiplies the
    # integral by the area ratio; divide by that ratio to keep the count.
    area_ratio = (height * width) / float(density.shape[0] * density.shape[1])
    return cv2.resize(density, (width, height), interpolation=cv2.INTER_LINEAR) / area_ratio


def crop_points(points, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """Select points inside a crop and translate them to crop coordinates."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return pts
    inside = (
        (pts[:, 0] >= x0)
        & (pts[:, 0] < x0 + width)
        & (pts[:, 1] >= y0)
        & (pts[:, 1] < y0 + height)
    )
    return pts[inside] - np.array([x0, y0], dtype=np.float64)
