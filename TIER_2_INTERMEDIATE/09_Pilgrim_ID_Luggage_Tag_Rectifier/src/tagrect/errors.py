"""Exception types raised by the tag rectifier package."""

from __future__ import annotations


class TagRectError(Exception):
    """Base class for every error raised by this package."""


class InputError(TagRectError):
    """The input could not be read, or is not a usable image."""


class DetectionError(TagRectError):
    """No plausible tag quadrilateral was found in the image."""


class OCRUnavailableError(TagRectError):
    """Text recognition was requested but no engine is installed."""
