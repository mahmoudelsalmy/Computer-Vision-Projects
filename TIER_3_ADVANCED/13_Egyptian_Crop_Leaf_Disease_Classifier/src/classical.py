"""Classical colour/texture descriptors with kNN and a linear model."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import data as image_data
from . import features

MODEL_NAMES = ("knn", "logreg")

_SEGMENTED_CACHE: Dict[str, Dict[str, str]] = {}


def make_model(name: str, seed: int = 0) -> Pipeline:
    if name == "knn":
        estimator = KNeighborsClassifier(
            n_neighbors=5, weights="distance", metric="euclidean", n_jobs=1
        )
    elif name == "logreg":
        estimator = LogisticRegression(
            max_iter=2000, C=1.0, n_jobs=1, random_state=seed
        )
    else:
        raise ValueError(f"unknown classical model {name!r}; expected one of {MODEL_NAMES}")
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def segmented_path(images_root: str, relative_path: str) -> str | None:
    """Locate the ``segmented`` counterpart of a colour image.

    The two trees differ in file name: the segmented copy is suffixed with
    ``_final_masked``. The UUID prefix that both names share is the join key.
    Directory listings are cached, because the same class directory is queried
    once per image.
    """
    directory, filename = os.path.split(relative_path)
    stem, _ = os.path.splitext(filename)
    uuid = stem.split("___")[0]
    candidate_dir = os.path.join(images_root, "segmented", directory)
    if not os.path.isdir(candidate_dir):
        return None
    mapping = _SEGMENTED_CACHE.get(candidate_dir)
    if mapping is None:
        mapping = {
            os.path.splitext(entry)[0].split("___")[0]: entry
            for entry in sorted(os.listdir(candidate_dir))
        }
        _SEGMENTED_CACHE[candidate_dir] = mapping
    match = mapping.get(uuid)
    return os.path.join(candidate_dir, match) if match else None


def build_feature_matrix(
    records: Sequence[Dict[str, str]],
    images_root: str,
    class_to_index: Dict[str, int],
    region: str = "full",
    variant: str = "color",
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, str]], Dict[str, int]]:
    """Descriptor matrix for ``records``.

    ``region`` selects the pixels described: ``full`` (whole image), ``leaf``
    (inside the leaf mask) or ``background`` (outside it). The latter two need
    the segmented rendering, so images without one, or whose region is too
    small to describe, are skipped and counted in the returned statistics.
    """
    if region not in ("full", "leaf", "background"):
        raise ValueError("region must be 'full', 'leaf' or 'background'")

    vectors: List[np.ndarray] = []
    labels: List[int] = []
    kept: List[Dict[str, str]] = []
    stats = {"requested": len(records), "used": 0, "missing_segmented": 0, "empty_region": 0}

    for record in records:
        image_path = os.path.join(images_root, variant, record["path"])
        rgb = image_data.load_rgb(image_path)

        mask = None
        if region != "full":
            seg_file = segmented_path(images_root, record["path"])
            if seg_file is None:
                stats["missing_segmented"] += 1
                continue
            leaf = image_data.leaf_mask(image_data.load_rgb(seg_file))
            mask = leaf if region == "leaf" else ~leaf
            if mask.sum() < 1:
                stats["empty_region"] += 1
                continue

        try:
            vectors.append(features.extract_features(rgb, mask=mask))
        except features.EmptyRegionError:
            stats["empty_region"] += 1
            continue
        labels.append(class_to_index[record["class_name"]])
        kept.append(record)

    stats["used"] = len(kept)
    if not kept:
        raise RuntimeError("no features could be extracted from the given records")
    return np.vstack(vectors), np.asarray(labels, dtype=np.int64), kept, stats
