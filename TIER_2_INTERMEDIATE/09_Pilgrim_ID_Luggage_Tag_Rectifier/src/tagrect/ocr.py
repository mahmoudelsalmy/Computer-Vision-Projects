"""Optional text extraction hook.

The engine is optional: importing this module never requires Tesseract, and
``is_available`` reports whether a usable installation is present. Callers that
need text check availability first and skip the stage otherwise.
"""

from __future__ import annotations

import functools
import shutil
from typing import Optional

import cv2
import numpy as np

from .errors import OCRUnavailableError

DEFAULT_LANGUAGE = "eng"
DEFAULT_PSM = 6


@functools.lru_cache(maxsize=1)
def _probe() -> tuple:
    """Return ``(available, reason)`` for the current interpreter."""
    if shutil.which("tesseract") is None:
        return False, "the tesseract executable is not on PATH"
    try:
        import pytesseract
    except ImportError:
        return False, "the pytesseract package is not installed"
    try:
        version = pytesseract.get_tesseract_version()
    except Exception as error:  # pragma: no cover - environment dependent
        return False, f"tesseract could not be started ({error})"
    try:
        languages = pytesseract.get_languages(config="")
    except Exception:  # pragma: no cover - environment dependent
        languages = []
    if DEFAULT_LANGUAGE not in languages and languages:
        return False, f"tesseract has no {DEFAULT_LANGUAGE!r} language data"
    return True, f"tesseract {version}"


def is_available() -> bool:
    """True when text extraction can actually run in this environment."""
    return _probe()[0]


def unavailable_reason() -> str:
    """Human readable explanation of why OCR cannot run, or the engine version."""
    return _probe()[1]


def reset_cache() -> None:
    """Clear the cached environment probe (used by tests)."""
    _probe.cache_clear()


def extract_text(
    image: np.ndarray,
    language: str = DEFAULT_LANGUAGE,
    psm: int = DEFAULT_PSM,
    upscale: float = 1.0,
) -> str:
    """Recognise text in a rectified tag.

    Small tags carry small glyphs, so the image is optionally upscaled before
    recognition; ``psm 6`` treats the input as a single uniform block, which
    suits a tag's short label lines.
    """
    if not is_available():
        raise OCRUnavailableError(f"Text recognition is unavailable: {unavailable_reason()}")
    if image is None or image.size == 0:
        raise ValueError("Cannot recognise text in an empty image.")

    import pytesseract

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if upscale and upscale > 1.0:
        gray = cv2.resize(
            gray,
            (int(round(gray.shape[1] * upscale)), int(round(gray.shape[0] * upscale))),
            interpolation=cv2.INTER_CUBIC,
        )
    config = f"--psm {int(psm)}"
    text: Optional[str] = pytesseract.image_to_string(
        gray, lang=language, config=config
    )
    return (text or "").strip()
