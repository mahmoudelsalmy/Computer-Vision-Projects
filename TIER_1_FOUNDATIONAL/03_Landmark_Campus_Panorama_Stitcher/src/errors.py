"""Error type raised when an image pair cannot be stitched."""


class StitchingError(RuntimeError):
    """Raised when the input images or the estimated geometry are unusable."""
