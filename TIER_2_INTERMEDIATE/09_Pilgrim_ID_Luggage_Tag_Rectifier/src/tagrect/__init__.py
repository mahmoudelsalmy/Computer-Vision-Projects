"""Rectification and illumination correction for ID cards and luggage tags.

The package is organised as:

``geometry``      quadrilateral ordering, side lengths, canonical output size
``detection``     tag corner detection with a line-fit refinement step
``rectification`` perspective warp to a canonical aspect ratio
``illumination``  white balance estimators and local contrast enhancement
``ocr``           optional text extraction hook
``pipeline``      end-to-end processing of one image
``synthetic``     reproducible synthetic tag renderer used by tests and benchmarks
``cli``           command line interface
"""

from __future__ import annotations

from .errors import DetectionError, InputError, OCRUnavailableError, TagRectError
from .geometry import ID_CARD_ASPECT
from .illumination import WB_METHODS
from .pipeline import RectifyOptions, RectifyResult, load_image, rectify

__all__ = [
    "DetectionError",
    "ID_CARD_ASPECT",
    "InputError",
    "OCRUnavailableError",
    "RectifyOptions",
    "RectifyResult",
    "TagRectError",
    "WB_METHODS",
    "load_image",
    "rectify",
]

__version__ = "1.0.0"
