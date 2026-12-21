"""SmartDoc 2015 Challenge 1: real smartphone frames with page ground truth.

The synthetic benchmark in ``scripts/benchmark.py`` renders pages, so it knows
their corners exactly. This module holds the helpers for the real-data
counterpart: the SmartDoc 2015 Challenge 1 collection, 24,889 frames from 150
handheld captures of printed pages on five backgrounds, with the quadrilateral
of the page annotated in every frame.

* Dataset: https://github.com/jchazalon/smartdoc15-ch1-dataset
* Archive: https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0/frames.tar.gz
* Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
* Citation: Burie et al., "ICDAR2015 Competition on Smartphone Document Capture
  and OCR (SmartDoc)", ICDAR 2015.

The archive is 1.0 GB and holds every frame, so it is streamed once and only a
fixed subset of frames is written to disk. ``metadata.csv.gz`` carries the
annotated corners and is the last member of the archive, so candidate frames are
collected during the same pass and the final selection is made from the metadata
afterwards. No dataset file is committed to the repository.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_URL = "https://github.com/jchazalon/smartdoc15-ch1-dataset"
ARCHIVE_URL = f"{REPO_URL}/releases/download/v2.0.0/frames.tar.gz"
CHECKSUM_URL = f"{REPO_URL}/releases/download/v2.0.0/sha256.chksum"
DATASET_TITLE = "SmartDoc 2015 Challenge 1 (smartphone-captured document frames)"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = (
    "SmartDoc 2015 Challenge 1 dataset by Jean-Christophe Burie, Joseph Chazalon, "
    "Mickael Coustaty, Sebastien Eskenazi, Muhammad Muzzamil Luqman, Maroua Mehri, "
    "Nibal Nayef, Jean-Marc Ogier, Sophea Prum and Marcal Rusinol, licensed CC BY 4.0"
)
CITATION = (
    "@inproceedings{burie2015smartdoc, title = {ICDAR2015 Competition on Smartphone "
    "Document Capture and OCR (SmartDoc)}, author = {Burie, Jean-Christophe and "
    "Chazalon, Joseph and Coustaty, Mickael and Eskenazi, Sebastien and Luqman, "
    "Muhammad Muzzamil and Mehri, Maroua and Nayef, Nibal and Ogier, Jean-Marc and "
    "Prum, Sophea and Rusinol, Marcal}, booktitle = {13th International Conference "
    "on Document Analysis and Recognition (ICDAR)}, year = {2015}}"
)

METADATA_MEMBER = "metadata.csv.gz"
BACKGROUNDS: Tuple[str, ...] = tuple(f"background{index:02d}" for index in range(1, 6))
MODEL_TYPES: Tuple[str, ...] = ("datasheet", "letter", "magazine", "paper", "patent", "tax")
#: One model per type: the five models of a type differ only in content.
CLIP_MODELS: Tuple[str, ...] = tuple(f"{name}001" for name in MODEL_TYPES)
#: Corners are annotated in the order top-left, bottom-left, bottom-right, top-right.
METADATA_CORNER_ORDER = ("tl", "bl", "br", "tr")
#: Default sampling of candidate frames inside every clip.
FRAME_STRIDE = 10
CANDIDATES_PER_CLIP = 24
FRAMES_PER_CLIP = 5
#: A frame is used only when the annotated page lies fully inside it, with this
#: many pixels to spare, because corner localisation needs four visible corners.
VISIBLE_MARGIN_PX = 2.0


class ChecksumError(RuntimeError):
    """Raised when the downloaded archive does not match the published checksum."""


class HashingReader:
    """Read wrapper that hashes every byte that passes through it."""

    def __init__(self, raw):
        self._raw = raw
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self._raw.read(size)
        if data:
            self.digest.update(data)
            self.bytes_read += len(data)
        return data

    def hexdigest(self) -> str:
        return self.digest.hexdigest()


def fetch_published_checksum(url: str = CHECKSUM_URL, timeout: float = 60.0) -> Optional[str]:
    """Return the published SHA-256 of ``frames.tar.gz``, or None if unavailable."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
    except OSError:
        return None
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 2 and "frames.tar.gz" in fields[-1] and len(fields[0]) == 64:
            return fields[0].lower()
        if len(fields) == 1 and len(fields[0]) == 64:
            return fields[0].lower()
    return None


def parse_metadata(payload: bytes) -> List[Dict[str, object]]:
    """Parse ``metadata.csv.gz`` into one record per annotated frame.

    Each record carries the frame path, the clip it belongs to and the page
    quadrilateral as ``corners`` in top-left, top-right, bottom-right,
    bottom-left order, in pixels of the frame.
    """
    if not payload:
        raise ValueError("metadata payload is empty")
    if payload[:2] == b"\x1f\x8b":
        import gzip

        payload = gzip.decompress(payload)
    text = payload.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    required = {"bg_name", "model_name", "modeltype_name", "image_path",
                "frame_index", "tl_x", "tl_y", "tr_x", "tr_y",
                "br_x", "br_y", "bl_x", "bl_y"}
    missing = required.difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"metadata is missing columns: {sorted(missing)}")

    records: List[Dict[str, object]] = []
    for row in reader:
        try:
            corners = np.float32([
                [float(row["tl_x"]), float(row["tl_y"])],
                [float(row["tr_x"]), float(row["tr_y"])],
                [float(row["br_x"]), float(row["br_y"])],
                [float(row["bl_x"]), float(row["bl_y"])],
            ])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(corners).all():
            continue
        records.append({
            "image_path": row["image_path"],
            "background": row["bg_name"],
            "model": row["model_name"],
            "model_type": row["modeltype_name"],
            "frame_index": int(row["frame_index"]),
            "corners": corners,
        })
    if not records:
        raise ValueError("metadata holds no annotated frames")
    return records


def frame_path_parts(name: str) -> Optional[Tuple[str, str, int]]:
    """Split ``background01/datasheet001/frame_0021.jpeg`` into its parts."""
    parts = name.split("/")
    if len(parts) != 3:
        return None
    background, model, filename = parts
    if not background.startswith("background") or not filename.startswith("frame_"):
        return None
    if not filename.endswith(".jpeg"):
        return None
    digits = filename[len("frame_"):-len(".jpeg")]
    if not digits.isdigit():
        return None
    return background, model, int(digits)


def is_candidate(name: str, models: Sequence[str] = CLIP_MODELS,
                 backgrounds: Sequence[str] = BACKGROUNDS,
                 stride: int = FRAME_STRIDE) -> bool:
    """True for a frame in a selected clip whose index falls on the stride."""
    parts = frame_path_parts(name)
    if parts is None:
        return False
    background, model, index = parts
    if background not in backgrounds or model not in models:
        return False
    if stride < 1:
        raise ValueError("stride must be at least 1")
    return index % stride == 0


def quad_fully_visible(corners: np.ndarray, width: int, height: int,
                       margin: float = VISIBLE_MARGIN_PX) -> bool:
    """True when all four annotated corners lie inside the frame."""
    if width < 2 or height < 2 or margin < 0:
        raise ValueError("invalid frame size or margin")
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] != 4 or not np.isfinite(points).all():
        return False
    inside = ((points[:, 0] >= margin) & (points[:, 0] <= width - 1 - margin)
              & (points[:, 1] >= margin) & (points[:, 1] <= height - 1 - margin))
    return bool(inside.all())


def evenly_spaced_indices(count: int, take: int) -> List[int]:
    """Pick ``take`` indices spread evenly over ``0..count-1``."""
    if count < 0 or take < 0:
        raise ValueError("count and take must not be negative")
    if count == 0 or take == 0:
        return []
    if take >= count:
        return list(range(count))
    if take == 1:
        return [count // 2]
    step = (count - 1) / (take - 1)
    chosen = {int(round(position * step)) for position in range(take)}
    return sorted(chosen)


def select_frames(records: Iterable[Dict[str, object]],
                  sizes: Dict[str, Tuple[int, int]],
                  frames_per_clip: int = FRAMES_PER_CLIP,
                  margin: float = VISIBLE_MARGIN_PX) -> List[Dict[str, object]]:
    """Choose a fixed, evenly spaced set of fully visible frames per clip.

    ``sizes`` maps an image path to ``(width, height)``. Frames whose annotated
    page leaves the frame are skipped, because their corners are not observable
    and no corner error can be measured against them.
    """
    if frames_per_clip < 1:
        raise ValueError("frames_per_clip must be at least 1")
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for record in records:
        path = str(record["image_path"])
        size = sizes.get(path)
        if size is None:
            continue
        width, height = size
        if not quad_fully_visible(record["corners"], width, height, margin):
            continue
        grouped.setdefault((str(record["background"]), str(record["model"])), []).append(record)

    selected: List[Dict[str, object]] = []
    for clip in sorted(grouped):
        frames = sorted(grouped[clip], key=lambda item: int(item["frame_index"]))
        for position in evenly_spaced_indices(len(frames), frames_per_clip):
            selected.append(frames[position])
    selected.sort(key=lambda item: (str(item["background"]), str(item["model"]),
                                    int(item["frame_index"])))
    return selected


def _open_stream(source):
    if isinstance(source, Path) or (isinstance(source, str) and "://" not in source):
        return open(Path(source), "rb")
    request = urllib.request.Request(str(source), headers={"User-Agent": "document-scanner-eval"})
    return urllib.request.urlopen(request, timeout=120)


def stream_subset(source, out_dir: Path, frames_per_clip: int = FRAMES_PER_CLIP,
                  stride: int = FRAME_STRIDE,
                  candidates_per_clip: int = CANDIDATES_PER_CLIP,
                  models: Sequence[str] = CLIP_MODELS,
                  backgrounds: Sequence[str] = BACKGROUNDS,
                  expected_sha256: Optional[str] = None,
                  progress=None) -> Dict[str, object]:
    """Stream the archive once, keep candidate frames, and write a manifest.

    Returns the manifest. The archive itself is never stored.
    """
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    metadata_payload = b""
    written: Dict[str, Path] = {}
    per_clip: Dict[Tuple[str, str], int] = {}

    stream = _open_stream(source)
    reader = HashingReader(stream)
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                if member.name == METADATA_MEMBER:
                    handle = archive.extractfile(member)
                    metadata_payload = handle.read() if handle else b""
                    continue
                if not is_candidate(member.name, models, backgrounds, stride):
                    continue
                parts = frame_path_parts(member.name)
                if parts is None:
                    continue
                clip = (parts[0], parts[1])
                if per_clip.get(clip, 0) >= candidates_per_clip:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                target = frames_dir / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(handle.read())
                written[member.name] = target
                per_clip[clip] = per_clip.get(clip, 0) + 1
                if progress is not None:
                    progress(len(written), reader.bytes_read)
    finally:
        stream.close()

    if expected_sha256 is not None:
        actual = reader.hexdigest()
        if actual != expected_sha256.lower():
            raise ChecksumError(
                f"archive checksum mismatch: expected {expected_sha256}, got {actual}")
    if not metadata_payload:
        raise ValueError("the archive did not contain metadata.csv.gz")
    if not written:
        raise ValueError("no candidate frames were found in the archive")

    records = [record for record in parse_metadata(metadata_payload)
               if str(record["image_path"]) in written]

    sizes: Dict[str, Tuple[int, int]] = {}
    for path, target in written.items():
        image = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"cannot decode frame {path}")
        sizes[path] = (int(image.shape[1]), int(image.shape[0]))

    selected = select_frames(records, sizes, frames_per_clip)

    kept = set()
    for record in selected:
        path = str(record["image_path"])
        kept.add(path)
        record["width"], record["height"] = sizes[path]
    for path, target in written.items():
        if path not in kept:
            target.unlink(missing_ok=True)
    for directory in sorted(frames_dir.glob("*/*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    for directory in sorted(frames_dir.glob("*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()

    manifest = {
        "dataset": DATASET_TITLE,
        "source": REPO_URL,
        "archive": ARCHIVE_URL,
        "licence": LICENCE,
        "licence_url": LICENCE_URL,
        "attribution": ATTRIBUTION,
        "citation": CITATION,
        "archive_sha256": reader.hexdigest(),
        "selection": {
            "rule": (
                "one model per model type (the *001 model of each of the six types) on "
                "all five backgrounds; frames sampled on a fixed stride of the clip; "
                "within each clip the fully visible frames are spread evenly"
            ),
            "backgrounds": list(backgrounds),
            "models": list(models),
            "frame_stride": stride,
            "candidates_per_clip": candidates_per_clip,
            "frames_per_clip": frames_per_clip,
            "visible_margin_px": VISIBLE_MARGIN_PX,
            "clips": len({(str(record["background"]), str(record["model"]))
                          for record in selected}),
        },
        "frames": [
            {
                "image_path": str(record["image_path"]),
                "background": str(record["background"]),
                "model": str(record["model"]),
                "model_type": str(record["model_type"]),
                "frame_index": int(record["frame_index"]),
                "width": int(record["width"]),
                "height": int(record["height"]),
                "corners": np.asarray(record["corners"], dtype=np.float64).round(3).tolist(),
            }
            for record in selected
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")
    return manifest


def load_manifest(path: Path) -> Dict[str, object]:
    """Read a manifest written by :func:`stream_subset`."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not manifest.get("frames"):
        raise ValueError("manifest lists no frames")
    for frame in manifest["frames"]:
        frame["corners"] = np.float32(frame["corners"])
    return manifest
