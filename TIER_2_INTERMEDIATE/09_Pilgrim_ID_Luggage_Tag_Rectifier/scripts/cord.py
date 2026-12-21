"""Shared helpers for the CORD v2 real-data evaluation.

CORD v2 is a dataset of real photographed Indonesian receipts with per-line and
per-word quadrilateral annotations.

* Dataset: https://huggingface.co/datasets/naver-clova-ix/cord-v2
* Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
* Citation: Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR
  Parsing", NeurIPS 2019 Workshop on Document Intelligence.

Only a bounded subset of the validation split is used here; the parquet archive
is never committed.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ID = "naver-clova-ix/cord-v2"
DATASET_URL = f"https://huggingface.co/datasets/{REPO_ID}"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = (
    "CORD v2 (Consolidated Receipt Dataset for Post-OCR Parsing) by Seunghyun "
    "Park, Seung Shin, Bado Lee, Junyeop Lee, Jaeheung Surh, Minjoon Seo and "
    "Hwalsuk Lee (NeurIPS 2019 Workshop on Document Intelligence), licensed "
    "CC BY 4.0"
)
CITATION = (
    "@inproceedings{park2019cord, title = {CORD: A Consolidated Receipt Dataset "
    "for Post-OCR Parsing}, author = {Park, Seunghyun and Shin, Seung and Lee, "
    "Bado and Lee, Junyeop and Surh, Jaeheung and Seo, Minjoon and Lee, Hwalsuk}, "
    "booktitle = {Workshop on Document Intelligence at NeurIPS 2019}, year = {2019}}"
)

SPLIT_FILE = "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet"

#: Characters kept when comparing OCR output with the reference text. Receipts
#: are full of currency separators and stray marks that no OCR engine agrees on,
#: so punctuation is normalised away and the comparison is on the words.
KEEP = re.compile(r"[^A-Z0-9 ]+")


def raw_url(relative_path: str) -> str:
    return f"{DATASET_URL}/resolve/main/{relative_path}"


def download(url: str, target: Path, force: bool = False) -> Path:
    target = Path(target)
    if target.exists() and target.stat().st_size > 0 and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as response:
        target.write_bytes(response.read())
    return target


def normalise_text(text: str) -> str:
    """Upper-case, strip punctuation and collapse whitespace for CER."""
    upper = (text or "").upper().replace("\u2013", "-").replace("\u2014", "-")
    cleaned = KEEP.sub(" ", upper)
    return " ".join(cleaned.split())


def quad_from_words(words: Sequence[Dict[str, object]]) -> Optional[np.ndarray]:
    """Four-point quadrilateral of a line, as the union of its word quads.

    Each word carries ``x1,y1`` (top-left), ``x2,y2`` (top-right), ``x3,y3``
    (bottom-right) and ``x4,y4`` (bottom-left). The line quad takes the extreme
    corner of every word so the union stays convex.
    """
    points: List[Tuple[float, float]] = []
    for word in words:
        quad = word.get("quad")
        if not isinstance(quad, dict):
            continue
        try:
            points.append((float(quad["x1"]), float(quad["y1"])))
            points.append((float(quad["x2"]), float(quad["y2"])))
            points.append((float(quad["x3"]), float(quad["y3"])))
            points.append((float(quad["x4"]), float(quad["y4"])))
        except (KeyError, TypeError, ValueError):
            continue
    if len(points) < 4:
        return None
    array = np.asarray(points, dtype=np.float64)
    sums = array.sum(axis=1)
    diffs = array[:, 0] - array[:, 1]
    quad = np.array(
        [
            array[int(np.argmin(sums))],  # top-left
            array[int(np.argmax(diffs))],  # top-right
            array[int(np.argmax(sums))],  # bottom-right
            array[int(np.argmin(diffs))],  # bottom-left
        ],
        dtype=np.float32,
    )
    if len(np.unique(np.round(quad, 2), axis=0)) != 4:
        return None
    return quad


def line_text(words: Sequence[Dict[str, object]]) -> str:
    return " ".join(str(word.get("text", "")).strip() for word in words).strip()


def levenshtein(reference: str, hypothesis: str) -> int:
    """Edit distance between two strings."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (0 if ref_char == hyp_char else 1)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER after normalisation; 0.0 is perfect, above 1.0 is possible."""
    ref = normalise_text(reference)
    hyp = normalise_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / float(len(ref))


def word_centres(words: Sequence[Dict[str, object]]) -> List[Tuple[float, float]]:
    centres: List[Tuple[float, float]] = []
    for word in words:
        quad = word.get("quad")
        if not isinstance(quad, dict):
            continue
        try:
            xs = [float(quad[key]) for key in ("x1", "x2", "x3", "x4")]
            ys = [float(quad[key]) for key in ("y1", "y2", "y3", "y4")]
        except (KeyError, TypeError, ValueError):
            continue
        centres.append((sum(xs) / 4.0, sum(ys) / 4.0))
    return centres


def tilt_degrees(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Inclination of the best-fit line through the points, in degrees.

    Positive means the text line descends to the right (image coordinates, y
    down). Fewer than two distinct x values gives ``None``.
    """
    if len(points) < 2:
        return None
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    if np.ptp(xs) < 1e-6:
        return None
    slope = np.polyfit(xs, ys, 1)[0]
    return float(np.degrees(np.arctan(slope)))


def load_receipts(parquet_path: Path, count: int, offset: int = 0) -> List[Dict[str, object]]:
    """Read ``count`` receipts from the parquet file with their line quads."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(str(parquet_path))
    receipts: List[Dict[str, object]] = []
    seen = 0
    for batch in parquet.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if seen < offset:
                seen += 1
                continue
            if len(receipts) >= count:
                return receipts
            seen += 1
            ground_truth = json.loads(row["ground_truth"])
            lines = []
            for entry in ground_truth.get("valid_line", []):
                words = entry.get("words", [])
                quad = quad_from_words(words)
                text = line_text(words)
                if quad is None or not text:
                    continue
                lines.append({"quad": quad, "text": text, "words": words})
            receipts.append(
                {
                    "image_bytes": row["image"]["bytes"],
                    "image_path": row["image"].get("path"),
                    "lines": lines,
                    "image_size": ground_truth.get("meta", {}).get("image_size"),
                }
            )
    return receipts


def subset_paths(root: Path) -> Dict[str, Path]:
    root = Path(root)
    return {
        "root": root,
        "parquet": root / "validation.parquet",
        "images": root / "images",
        "manifest": root / "subset.json",
    }


def load_manifest(root: Path) -> Optional[Dict[str, object]]:
    path = subset_paths(root)["manifest"]
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
