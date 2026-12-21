"""Run the detector over a directory of photographs.

The benchmark in ``scripts/benchmark.py`` renders its frames, so its ground truth
is exact and its numbers are about the algorithm. This module does the opposite
job: it runs the same detector on real photographs, where nothing is known
except what is visible, and reports what came back. It is deliberately not
called a benchmark, because a handful of photographs is not one.

Two uses:

* the five photographs in ``data/real_images``, which OpenCV publishes with the
  ArUco module and which are the only real marker images with a clear licence
  available offline here;
* the owner's own captures, dropped into a directory, which is the route the
  README documents for turning this into a real benchmark with no licensing
  question at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .markers import MarkerDetector

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# The dictionary each published photograph was taken for.  The OpenCV ArUco
# tutorial uses DICT_6X6_250 for singlemarkersoriginal.jpg, and the two
# chessboard photographs were taken with the same sheet.  The two boards below
# carry no dictionary that OpenCV's predefined sets recognise, which the check
# reports rather than hiding.
KNOWN_DICTIONARIES = {
    "choriginal.jpg": "DICT_6X6_250",
    "chocclusion_original.jpg": "DICT_6X6_250",
    "singlemarkersoriginal.jpg": "DICT_6X6_250",
    "diamondmarkers.jpg": "DICT_4X4_50",
    "gboriginal.jpg": "DICT_4X4_50",
}

# A capture name of the form  <dictionary>_<size>mm_<distance>m_<angle>deg_<n>
# is grouped by distance and angle.  Anything else is reported on its own row.
CAPTURE_PATTERN = re.compile(
    r"^(?P<dictionary>[A-Za-z0-9]+)_(?P<size>\d+)mm_(?P<distance>\d+(?:\.\d+)?)m_"
    r"(?P<angle>\d+)deg_(?P<index>\d+)$"
)


@dataclass
class ImageCheck:
    """What the detector returned for one photograph."""

    name: str
    width: int
    height: int
    dictionary: str
    marker_ids: list[int]
    side_lengths_px: list[float]
    control_dictionary: str
    control_ids: list[int]

    @property
    def count(self) -> int:
        return len(self.marker_ids)

    @property
    def duplicate_ids(self) -> list[int]:
        seen = set()
        duplicates = []
        for marker_id in self.marker_ids:
            if marker_id in seen and marker_id not in duplicates:
                duplicates.append(marker_id)
            seen.add(marker_id)
        return duplicates

    def as_dict(self) -> dict:
        return {
            "image": self.name,
            "width": self.width,
            "height": self.height,
            "dictionary": self.dictionary,
            "markers_detected": self.count,
            "marker_ids": self.marker_ids,
            "duplicate_ids": self.duplicate_ids,
            "side_length_px_min": round(min(self.side_lengths_px), 1) if self.side_lengths_px else None,
            "side_length_px_max": round(max(self.side_lengths_px), 1) if self.side_lengths_px else None,
            "control_dictionary": self.control_dictionary,
            "control_markers_detected": len(self.control_ids),
            "control_marker_ids": self.control_ids,
        }


def list_images(directory: str | Path, recursive: bool = False) -> list[Path]:
    """Every image file in ``directory``, sorted by name."""
    location = Path(directory)
    if not location.is_dir():
        raise FileNotFoundError(f"not a directory: {location}")
    pattern = "**/*" if recursive else "*"
    files = [
        path
        for path in sorted(location.glob(pattern))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not files:
        raise ValueError(
            f"no images in {location}; expected one of {', '.join(IMAGE_SUFFIXES)}"
        )
    return files


def check_image(
    path: str | Path,
    dictionary: str,
    control_dictionary: str = "DICT_4X4_50",
) -> ImageCheck:
    """Detect markers in one photograph, and again with a control dictionary.

    The control run is the point of the exercise as much as the real one: a
    wrong dictionary does not reliably return nothing, so the check records what
    a mismatched dictionary claims to see.
    """
    location = Path(path)
    image = cv2.imread(str(location), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {location}")

    detections = MarkerDetector(dictionary).detect(image)
    control = MarkerDetector(control_dictionary).detect(image)
    return ImageCheck(
        name=location.name,
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        dictionary=dictionary,
        marker_ids=[detection.marker_id for detection in detections],
        side_lengths_px=[detection.side_length_px() for detection in detections],
        control_dictionary=control_dictionary,
        control_ids=[detection.marker_id for detection in control],
    )


def check_directory(
    directory: str | Path,
    dictionary: str | None = None,
    control_dictionary: str = "DICT_4X4_50",
    recursive: bool = False,
) -> list[ImageCheck]:
    """Check every image in a directory.

    ``dictionary`` overrides the per-file table for the published photographs,
    which is what an owner's own capture directory wants.
    """
    results = []
    for path in list_images(directory, recursive=recursive):
        chosen = dictionary or KNOWN_DICTIONARIES.get(path.name, "DICT_4X4_50")
        results.append(check_image(path, chosen, control_dictionary))
    return results


def parse_capture_name(name: str) -> dict | None:
    """Split a documented capture filename into its grid coordinates."""
    stem = Path(name).stem
    match = CAPTURE_PATTERN.match(stem)
    if match is None:
        return None
    return {
        "dictionary": match.group("dictionary"),
        "size_mm": int(match.group("size")),
        "distance_m": float(match.group("distance")),
        "angle_deg": int(match.group("angle")),
        "index": int(match.group("index")),
    }


def summarise_captures(checks: list[ImageCheck]) -> list[dict]:
    """Detection rate per (distance, angle) cell for files that follow the name scheme.

    Returns an empty list when no file follows it, so a directory of arbitrary
    photographs is reported row by row instead of being forced into a grid.
    """
    cells: dict[tuple[float, int], list[int]] = {}
    for check in checks:
        parsed = parse_capture_name(check.name)
        if parsed is None:
            continue
        cells.setdefault((parsed["distance_m"], parsed["angle_deg"]), []).append(check.count)
    rows = []
    for (distance, angle), counts in sorted(cells.items()):
        frames = len(counts)
        detected = sum(1 for count in counts if count > 0)
        rows.append(
            {
                "distance_m": distance,
                "angle_deg": angle,
                "frames": frames,
                "frames_with_a_marker": detected,
                "detection_rate": detected / frames,
            }
        )
    return rows
