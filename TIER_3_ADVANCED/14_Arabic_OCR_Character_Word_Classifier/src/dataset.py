"""AHCD dataset access: file discovery, label parsing, splits and augmentation.

The Arabic Handwritten Characters Dataset (AHCD) stores one isolated character
per 32x32 greyscale PNG. Labels are 1..28 and follow the Arabic alphabetical
order; the mapping in ``CLASS_TABLE`` was checked visually against rendered
samples (see ``docs/results/class_samples.png`` and the README).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

INPUT_SIZE = 32
NUM_CLASSES = 28

# label -> (Arabic letter, transliteration)
CLASS_TABLE: Dict[int, Tuple[str, str]] = {
    1: ("ا", "alef"),
    2: ("ب", "beh"),
    3: ("ت", "teh"),
    4: ("ث", "theh"),
    5: ("ج", "jeem"),
    6: ("ح", "hah"),
    7: ("خ", "khah"),
    8: ("د", "dal"),
    9: ("ذ", "thal"),
    10: ("ر", "reh"),
    11: ("ز", "zay"),
    12: ("س", "seen"),
    13: ("ش", "sheen"),
    14: ("ص", "sad"),
    15: ("ض", "dad"),
    16: ("ط", "tah"),
    17: ("ظ", "zah"),
    18: ("ع", "ain"),
    19: ("غ", "ghain"),
    20: ("ف", "feh"),
    21: ("ق", "qaf"),
    22: ("ك", "kaf"),
    23: ("ل", "lam"),
    24: ("م", "meem"),
    25: ("ن", "noon"),
    26: ("ه", "heh"),
    27: ("و", "waw"),
    28: ("ي", "yeh"),
}

LABEL_PATTERN = re.compile(r"id_(\d+)_label_(\d+)\.png$", re.IGNORECASE)


def class_mapping() -> List[dict]:
    """Model index (0..27) -> dataset label -> character, as a serialisable list."""
    return [
        {"index": idx, "label": label, "char": char, "name": name}
        for idx, (label, (char, name)) in enumerate(sorted(CLASS_TABLE.items()))
    ]


def label_to_index(label: int) -> int:
    """Map an AHCD label (1..28) to a contiguous model index (0..27)."""
    if label not in CLASS_TABLE:
        raise ValueError(f"label {label} is outside the AHCD label range 1..{NUM_CLASSES}")
    return label - 1


def index_to_label(index: int) -> int:
    if not 0 <= index < NUM_CLASSES:
        raise ValueError(f"index {index} is outside 0..{NUM_CLASSES - 1}")
    return index + 1


def parse_label_from_filename(name: str) -> int:
    """Extract the class label from an AHCD file name such as ``id_42_label_7.png``."""
    match = LABEL_PATTERN.search(os.path.basename(str(name)))
    if match is None:
        raise ValueError(f"file name does not match 'id_<id>_label_<label>.png': {name!r}")
    label = int(match.group(2))
    if label not in CLASS_TABLE:
        raise ValueError(f"label {label} parsed from {name!r} is outside 1..{NUM_CLASSES}")
    return label


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def discover(directory: str | Path) -> List[Sample]:
    """List ``*.png`` files in a directory and parse their labels."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {directory}")
    samples: List[Sample] = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() != ".png":
            continue
        samples.append(Sample(path=path, label=parse_label_from_filename(path.name)))
    if not samples:
        raise FileNotFoundError(f"no PNG samples found in {directory}")
    return samples


def split_dir(data_root: str | Path, split: str) -> Path:
    """Resolve ``<root>/train`` or ``<root>/test`` inside an extracted AHCD tree."""
    root = Path(data_root)
    candidates = {
        "train": [
            root / "train",
            root / "Train Images 13440x32x32" / "train",
        ],
        "test": [
            root / "test",
            root / "Test Images 3360x32x32" / "test",
        ],
    }
    if split not in candidates:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    for candidate in candidates[split]:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"could not find the {split!r} split under {root}; run scripts/fetch_ahcd.py first"
    )


def stratified_split(
    labels: Sequence[int],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split indices into train/validation, keeping the class balance of each."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    labels_arr = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for label in np.unique(labels_arr):
        idx = np.flatnonzero(labels_arr == label)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction)))
        val_idx.extend(int(i) for i in idx[:n_val])
        train_idx.extend(int(i) for i in idx[n_val:])
    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


def load_image(path: str | Path, size: int = INPUT_SIZE) -> np.ndarray:
    """Read a greyscale character image as a float32 array scaled to [0, 1]."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    if image.shape != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def random_affine(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small rotation/translation/scale jitter; keeps the black background."""
    h, w = image.shape[:2]
    angle = float(rng.uniform(-10, 10))
    scale = float(rng.uniform(0.9, 1.1))
    tx = float(rng.uniform(-2, 2))
    ty = float(rng.uniform(-2, 2))
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    warped = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped


class AhcdDataset(Dataset):
    """In-memory AHCD split. Images are decoded once and kept as uint8 arrays."""

    def __init__(
        self,
        samples: Sequence[Sample],
        size: int = INPUT_SIZE,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        # Single-threaded decoding: OpenCV's parallel PNG decoder fails
        # intermittently when the process is limited to one CPU.
        cv2.setNumThreads(1)
        self.samples = list(samples)
        self.size = size
        self.augment = augment
        self.seed = seed
        self.images = np.zeros((len(self.samples), size, size), dtype=np.uint8)
        for i, sample in enumerate(self.samples):
            image = cv2.imread(str(sample.path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"could not read image: {sample.path}")
            if image.shape != (size, size):
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            self.images[i] = image
        self.targets = np.array([label_to_index(s.label) for s in self.samples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.augment:
            rng = np.random.default_rng((self.seed, index, int(torch.randint(0, 2**31 - 1, (1,)).item())))
            image = np.clip(random_affine(image, rng), 0, 255).astype(np.uint8)
        tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor, torch.tensor(int(self.targets[index]), dtype=torch.long)

    def class_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for label in self.targets.tolist():
            counts[label] = counts.get(label, 0) + 1
        return counts
