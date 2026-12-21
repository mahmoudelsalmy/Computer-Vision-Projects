"""The optional text-recognition hook."""

from __future__ import annotations

import numpy as np
import pytest

import tagrect.ocr as ocr_module
from tagrect.errors import OCRUnavailableError
from tagrect.synthetic import render_card


def test_availability_probe_is_consistent():
    first = ocr_module.is_available()
    ocr_module.reset_cache()
    assert ocr_module.is_available() == first
    assert isinstance(ocr_module.unavailable_reason(), str)
    assert ocr_module.unavailable_reason()


def test_extract_text_raises_when_no_engine_is_present(monkeypatch):
    monkeypatch.setattr(ocr_module, "_probe", lambda: (False, "no engine installed"))
    monkeypatch.setattr(ocr_module, "is_available", lambda: False)
    with pytest.raises(OCRUnavailableError):
        ocr_module.extract_text(np.zeros((60, 200, 3), np.uint8))


def test_extract_text_rejects_an_empty_image():
    if not ocr_module.is_available():
        pytest.skip("no text-recognition engine in this environment")
    with pytest.raises(ValueError):
        ocr_module.extract_text(np.zeros((0, 0, 3), np.uint8))


def test_extract_text_reads_a_rendered_label():
    if not ocr_module.is_available():
        pytest.skip("no text-recognition engine in this environment")
    rng = np.random.default_rng(17)
    card, lines, region = render_card(rng, width=760, lines=["AHMED HASSAN", "ID 471123"])
    x0, y0, x1, y1 = region
    crop = card[y0:y1, x0:x1]
    text = ocr_module.extract_text(crop, upscale=2.0)
    assert isinstance(text, str)
    # The engine must recover at least the digits of the identifier.
    assert "471123" in text.replace(" ", "")


def test_upscale_option_is_accepted():
    if not ocr_module.is_available():
        pytest.skip("no text-recognition engine in this environment")
    rng = np.random.default_rng(19)
    card, _, region = render_card(rng, width=600, lines=["NOUR ZAKI", "ID 555111"])
    x0, y0, x1, y1 = region
    crop = card[y0:y1, x0:x1]
    assert isinstance(ocr_module.extract_text(crop, upscale=1.0), str)
