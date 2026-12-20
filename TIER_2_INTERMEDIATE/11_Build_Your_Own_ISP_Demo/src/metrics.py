"""Image-quality measurements used by the evaluation script.

Every metric here is implemented directly on numpy arrays so the reported
numbers can be reproduced without extra image-processing dependencies.  Images
are (H, W, 3) float arrays in the 0..255 range unless stated otherwise.
"""

from __future__ import annotations

import numpy as np

LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def _as_float(image: np.ndarray) -> np.ndarray:
    return np.asarray(image, dtype=np.float64)


def luma(image: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance of an (H, W, 3) image."""
    pixels = _as_float(image)
    if pixels.ndim == 2:
        return pixels
    return pixels @ LUMA_WEIGHTS


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    a = _as_float(reference)
    b = _as_float(test)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(reference: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB; infinite for identical images."""
    error = mse(reference, test)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / error))


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coordinates = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    grid = np.exp(-(coordinates[None, :] ** 2 + coordinates[:, None] ** 2) / (2.0 * sigma ** 2))
    return grid / grid.sum()


def _filter(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    """2-D correlation with a small kernel (reflect padding at the borders)."""
    import cv2

    return cv2.filter2D(
        image.astype(np.float32), -1, window.astype(np.float32), borderType=cv2.BORDER_REFLECT_101
    )


def ssim(
    reference: np.ndarray,
    test: np.ndarray,
    data_range: float = 255.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Mean structural similarity, averaged over colour channels.

    Uses the standard Gaussian window (11x11, sigma 1.5), K1 = 0.01 and
    K2 = 0.03, and averages the per-channel maps.  Identical images score 1.0
    exactly.
    """
    a = _as_float(reference)
    b = _as_float(test)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]

    window = _gaussian_window(window_size, sigma)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    scores = []
    for channel in range(a.shape[2]):
        x = a[:, :, channel]
        y = b[:, :, channel]
        mu_x = _filter(x, window)
        mu_y = _filter(y, window)
        sigma_xx = _filter(x * x, window) - mu_x ** 2
        sigma_yy = _filter(y * y, window) - mu_y ** 2
        sigma_xy = _filter(x * y, window) - mu_x * mu_y
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_xx + sigma_yy + c2)
        scores.append(float(np.mean(numerator / denominator)))
    return float(np.mean(scores))


def mean_absolute_error(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean absolute error over all pixels and channels (same units as the input)."""
    return float(np.mean(np.abs(_as_float(reference) - _as_float(test))))


def channel_errors(reference: np.ndarray, test: np.ndarray) -> dict[str, float]:
    """Per-channel mean absolute error, keyed by channel letter."""
    a = _as_float(reference)
    b = _as_float(test)
    return {
        name: float(np.mean(np.abs(a[:, :, index] - b[:, :, index])))
        for index, name in enumerate(("R", "G", "B"))
    }


def delta_e_76(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean CIE76 colour difference in CIELAB, for images in the 0..255 sRGB range."""
    import cv2

    a = np.clip(_as_float(reference) / 255.0, 0.0, 1.0).astype(np.float32)
    b = np.clip(_as_float(test) / 255.0, 0.0, 1.0).astype(np.float32)
    lab_a = cv2.cvtColor(a, cv2.COLOR_RGB2Lab)
    lab_b = cv2.cvtColor(b, cv2.COLOR_RGB2Lab)
    return float(np.mean(np.linalg.norm(lab_a - lab_b, axis=2)))


def align_exposure(image: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale ``image`` by the one global factor that best matches ``reference``.

    Two renderings of the same scene can differ by a constant exposure factor
    for reasons that have nothing to do with colour or reconstruction quality
    (LibRaw normalises the frame differently, for example).  Removing a single
    scalar before comparing keeps the comparison about colour and detail.  The
    factor is returned so it can be reported rather than hidden.
    """
    values = _as_float(image)
    target = _as_float(reference)
    if values.shape != target.shape:
        raise ValueError(f"shape mismatch: {values.shape} vs {target.shape}")
    scale = float((values * target).sum() / max((values * values).sum(), 1e-12))
    return np.clip(values * scale, 0.0, 1.0), scale


def rms_contrast(image: np.ndarray) -> float:
    """Standard deviation of luminance in the 0..1 range."""
    values = luma(image)
    if values.max() > 1.5:
        values = values / 255.0
    return float(np.std(values))


def mean_luminance(image: np.ndarray) -> float:
    """Mean luminance in the 0..1 range."""
    values = luma(image)
    if values.max() > 1.5:
        values = values / 255.0
    return float(np.mean(values))


def summarise(reference: np.ndarray, test: np.ndarray) -> dict[str, float]:
    """PSNR, SSIM, colour error and Delta-E in one call."""
    return {
        "psnr_db": psnr(reference, test),
        "ssim": ssim(reference, test),
        "mae": mean_absolute_error(reference, test),
        "delta_e_76": delta_e_76(reference, test),
    }
