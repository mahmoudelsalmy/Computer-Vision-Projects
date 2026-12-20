"""Multi-exposure HDR fusion for harsh, high-contrast lighting.

Submodules
----------
exposure
    Read exposure times from EXIF, or take them explicitly. Refuses to invent them.
io
    Image loading, size validation and sRGB transfer functions.
merge
    Radiometric merge of a bracket into a linear radiance map (Debevec & Malik).
tonemap
    Tone mapping of the radiance map to a displayable 8-bit image.
metrics
    Clipping and dynamic-range statistics shared by the CLI and the benchmark.
pipeline
    End-to-end orchestration used by the CLI and by the benchmark.
synthetic
    Synthetic ground-truth scenes and camera model used by the benchmark and tests.
"""

from .exposure import (
    ExposureBracket,
    ExposureError,
    MissingExposureMetadataError,
    parse_exposure,
    resolve_exposures,
)
from .io import ImageLoadError, ImageSizeMismatchError, load_images
from .merge import merge_bracket
from .pipeline import PipelineResult, run_pipeline
from .tonemap import TONE_MAPPERS, tone_map

__version__ = "1.0.0"

__all__ = [
    "ExposureBracket",
    "ExposureError",
    "ImageLoadError",
    "ImageSizeMismatchError",
    "MissingExposureMetadataError",
    "PipelineResult",
    "TONE_MAPPERS",
    "load_images",
    "merge_bracket",
    "parse_exposure",
    "resolve_exposures",
    "run_pipeline",
    "tone_map",
]
