"""Read a real camera RAW file so the pipeline can run on measured sensor data.

The synthetic scene is what makes the stage-by-stage numbers meaningful, because
its ground truth is exact by construction.  A real RAW file has no ground truth,
so this module does only the part that can be done honestly: it reads the
sensor mosaic together with the metadata the camera itself recorded, so that
every stage is fed measured values instead of generated ones:

* the CFA layout, read from the file rather than assumed;
* the black pedestal and the white level, in sensor units (DN);
* the as-shot white-balance multipliers;
* the camera-to-XYZ matrix, from which the camera-to-sRGB matrix is derived.

``rawpy`` (a wrapper around LibRaw) is optional.  Install it with
``pip install -r requirements-raw.txt``.  Nothing in the test suite or in the
synthetic evaluation imports it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import cfa

# LibRaw numbers its colour channels R, G, B, G2 as 0, 1, 2, 3.  A Bayer tile is
# named here by the same letters used in cfa.py, so a 2x2 pattern converts
# directly: [[0, 1], [3, 2]] is "RGGB".
_RAWPY_CHANNEL_LETTERS = {0: "R", 1: "G", 2: "B", 3: "G"}

# sRGB primaries, IEC 61966-2-1 (D65 white point).  Combined with LibRaw's
# camera-to-XYZ matrix this gives the camera-to-sRGB matrix the pipeline's
# colour-correction stage expects.
XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)

RAW_SUFFIXES = (".cr3", ".cr2", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng",
                ".raf", ".orf", ".rw2", ".pef", ".srw", ".raw", ".rwl", ".3fr", ".fff",
                ".iiq", ".mos", ".mrw", ".x3f")

INSTALL_HINT = "rawpy is needed to read a RAW file: pip install -r requirements-raw.txt"


class RawReadError(RuntimeError):
    """Raised when a RAW file cannot be read or is not a 2x2 Bayer file."""


def require_rawpy():
    """Import rawpy, or explain how to install it."""
    try:
        import rawpy
    except ImportError:  # pragma: no cover - exercised only without rawpy
        raise RawReadError(INSTALL_HINT) from None
    return rawpy


def pattern_name(raw_pattern, top_margin: int = 0, left_margin: int = 0) -> str:
    """Convert a LibRaw 2x2 pattern into one of ``cfa.PATTERNS``.

    ``raw_pattern`` holds LibRaw channel numbers (0=R, 1=G, 2=B, 3=G2).  The
    pattern describes the top-left corner of the *uncropped* frame, so when the
    visible area starts at an odd row or column the tile has to be rolled by one
    position before it describes the visible pixels.
    """
    tile = np.asarray(raw_pattern)
    if tile.shape != (2, 2):
        raise RawReadError(
            f"only 2x2 Bayer sensors are supported; this file reports a {tile.shape} "
            "colour pattern (X-Trans and four-colour sensors are not handled)"
        )
    letters = np.empty((2, 2), dtype="<U1")
    for row in range(2):
        for column in range(2):
            value = int(tile[row, column])
            if value not in _RAWPY_CHANNEL_LETTERS:
                raise RawReadError(f"unexpected channel index {value} in the CFA pattern")
            letters[row, column] = _RAWPY_CHANNEL_LETTERS[value]
    if top_margin % 2 or left_margin % 2:
        letters = np.roll(letters, (-(top_margin % 2), -(left_margin % 2)), axis=(0, 1))
    name = "".join(letters.reshape(-1))
    try:
        return cfa.validate_pattern(name)
    except ValueError as error:
        raise RawReadError(f"could not name the CFA pattern: {error}") from None


def as_shot_gains(camera_whitebalance) -> np.ndarray:
    """Turn LibRaw's as-shot multipliers into gains anchored on green.

    LibRaw reports four multipliers (R, G, B, G2) scaled so that green is 1024.
    The pipeline anchors its own gains on green, so the two are directly
    comparable once both are divided by the green value.
    """
    values = np.asarray(camera_whitebalance, dtype=np.float64).reshape(-1)
    if values.size < 3:
        raise RawReadError("the file has no as-shot white balance")
    red, green, blue = float(values[0]), float(values[1]), float(values[2])
    if min(red, green, blue) <= 0.0:
        raise RawReadError(f"as-shot white balance is not usable: {values.tolist()}")
    gains = np.array([red, green, blue], dtype=np.float64) / green
    return gains.astype(np.float32)


def camera_to_srgb(rgb_xyz_matrix) -> np.ndarray:
    """Camera-to-sRGB matrix from LibRaw's camera-to-XYZ matrix."""
    matrix = np.asarray(rgb_xyz_matrix, dtype=np.float64)
    if matrix.shape not in {(3, 3), (4, 3)}:
        raise RawReadError(f"unexpected camera-to-XYZ matrix shape {matrix.shape}")
    camera_to_xyz = matrix[:3, :]
    if not np.all(np.isfinite(camera_to_xyz)):
        raise RawReadError("the camera-to-XYZ matrix is not finite")
    return (XYZ_TO_SRGB @ camera_to_xyz).astype(np.float32)


def file_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, so a run can be tied to the exact bytes it used."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class RealRaw:
    """One decoded RAW file: the visible mosaic plus the camera's own metadata."""

    path: Path
    make: str
    model: str
    mosaic: np.ndarray  # (H, W) uint16, visible area, sensor units
    pattern: str
    black_level: int
    white_level: int
    as_shot_gains: np.ndarray  # (3,) float32, anchored on green
    camera_to_srgb: np.ndarray  # (3, 3) float32
    sha256: str
    byte_size: int
    _black_levels: tuple[int, ...] = (0, 0, 0, 0)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.mosaic.shape[0]), int(self.mosaic.shape[1])

    @property
    def black_level_per_channel(self) -> list[int]:
        """The pedestal the file records for each CFA channel."""
        return [int(value) for value in self._black_levels]

    @property
    def bit_depth(self) -> int:
        """Bits needed to hold the white level, e.g. 14 for a white level of 16383."""
        return int(np.ceil(np.log2(self.white_level + 1)))

    def crop(self, height: int, width: int, top: int | None = None, left: int | None = None) -> np.ndarray:
        """Return an even-aligned crop, centred by default.

        The offsets are forced to even values so the crop starts on the same CFA
        phase as the full frame; otherwise the pattern name would no longer
        describe the crop.
        """
        frame_height, frame_width = self.shape
        if height > frame_height or width > frame_width:
            raise ValueError(
                f"crop {width}x{height} does not fit in the {frame_width}x{frame_height} frame"
            )
        if height % 2 or width % 2:
            raise ValueError(f"crop size must be even, got {width}x{height}")
        if top is None:
            top = (frame_height - height) // 2
        if left is None:
            left = (frame_width - width) // 2
        top = (int(top) // 2) * 2
        left = (int(left) // 2) * 2
        if top < 0 or left < 0 or top + height > frame_height or left + width > frame_width:
            raise ValueError(
                f"crop {width}x{height} at ({left}, {top}) falls outside the "
                f"{frame_width}x{frame_height} frame"
            )
        return np.ascontiguousarray(self.mosaic[top : top + height, left : left + width])

    def summary(self) -> dict:
        """Everything a results file should record about the input file."""
        return {
            "file": self.path.name,
            "make": self.make,
            "model": self.model,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "frame_width": self.shape[1],
            "frame_height": self.shape[0],
            "pattern": self.pattern,
            "black_level": self.black_level,
            "black_level_per_channel": self.black_level_per_channel,
            "white_level": self.white_level,
            "bit_depth": self.bit_depth,
            "as_shot_gains": [float(value) for value in self.as_shot_gains],
            "camera_to_srgb": [[float(value) for value in row] for row in self.camera_to_srgb],
        }


def load(path: str | Path) -> RealRaw:
    """Decode a RAW file into a :class:`RealRaw`."""
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(f"RAW file not found: {location}")
    if location.suffix.lower() not in RAW_SUFFIXES:
        raise ValueError(
            f"{location.name} does not look like a RAW file; expected one of "
            f"{', '.join(RAW_SUFFIXES)}"
        )
    rawpy = require_rawpy()
    try:
        with rawpy.imread(str(location)) as handle:
            mosaic = np.ascontiguousarray(handle.raw_image_visible)
            sizes = handle.sizes
            pattern = pattern_name(
                handle.raw_pattern, int(sizes.top_margin), int(sizes.left_margin)
            )
            black_levels = np.asarray(handle.black_level_per_channel, dtype=np.int64).reshape(-1)
            black_level = int(round(float(np.median(black_levels))))
            white_level = int(handle.white_level)
            gains = as_shot_gains(handle.camera_whitebalance)
            matrix = camera_to_srgb(handle.rgb_xyz_matrix)
            # LibRaw exposes make/model only in newer builds; the results file
            # records the camera name from the source note either way.
            metadata = getattr(handle, "metadata", None)
            make = str(getattr(metadata, "make", "") or "")
            model = str(getattr(metadata, "model", "") or "")
    except RawReadError:
        raise
    except Exception as error:  # LibRaw raises its own exception types
        raise RawReadError(f"could not decode {location.name}: {error}") from None

    if mosaic.ndim != 2:
        raise RawReadError(f"expected a single-channel mosaic, got shape {mosaic.shape}")
    if white_level <= black_level:
        raise RawReadError(
            f"white level {white_level} is not above the black level {black_level}"
        )
    return RealRaw(
        path=location,
        make=make,
        model=model,
        mosaic=mosaic,
        pattern=pattern,
        black_level=black_level,
        white_level=white_level,
        as_shot_gains=gains,
        camera_to_srgb=matrix,
        sha256=file_digest(location),
        byte_size=location.stat().st_size,
        _black_levels=tuple(int(value) for value in black_levels),
    )


def linear_reference(path: str | Path) -> np.ndarray:
    """LibRaw's own development of the same file, in linear sRGB.

    Used as a comparison target, not as ground truth: it is the output of a
    different ISP (LibRaw's demosaic, its matrix, its white balance), so the
    numbers measured against it say how far this pipeline's result is from that
    render, not how wrong it is.

    The image is returned as float32 in 0..1 with no tone curve applied
    (``gamma=(1, 1)``), which is the only space in which the comparison with the
    pipeline's own linear stages is meaningful.
    """
    rawpy = require_rawpy()
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(f"RAW file not found: {location}")
    try:
        with rawpy.imread(str(location)) as handle:
            image = handle.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),
                output_color=rawpy.ColorSpace.sRGB,
            )
    except Exception as error:
        raise RawReadError(f"could not develop {location.name}: {error}") from None
    return np.clip(np.asarray(image, dtype=np.float32) / 65535.0, 0.0, 1.0)
