"""Image loading, leaf/background masks and dataset objects."""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageLoadError(RuntimeError):
    """Raised when a file cannot be decoded as an RGB image."""


def load_rgb(path: str) -> np.ndarray:
    """Read an image as a uint8 RGB array, or raise :class:`ImageLoadError`."""
    try:
        with Image.open(path) as handle:
            return np.asarray(handle.convert("RGB"), dtype=np.uint8)
    except FileNotFoundError as exc:
        raise ImageLoadError(f"image not found: {path}") from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"cannot decode image {path}: {exc}") from exc


def leaf_mask(segmented_rgb: np.ndarray, threshold: int = 8) -> np.ndarray:
    """Boolean mask of leaf pixels in a PlantVillage ``segmented`` image.

    Those images place the leaf on a black field, so any pixel with a channel
    above ``threshold`` belongs to the leaf. The mask is dilated by one pixel to
    absorb the anti-aliased rim that would otherwise sit in the background
    region.
    """
    mask = segmented_rgb.max(axis=2) > threshold
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    grown = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= padded[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]]
    return grown


def build_transforms(train: bool, size: int = 224) -> Callable:
    """Augmentation for training; deterministic resize and crop otherwise."""
    from torchvision import transforms

    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(size * 1.14)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ManifestDataset(Dataset):
    """Images listed in a split manifest, read from ``root/<variant>/<path>``.

    A missing or undecodable file raises :class:`ImageLoadError` naming the
    file, instead of being skipped. Silently dropping samples would change the
    denominator of every reported metric without saying so.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, str]],
        root: str,
        variant: str,
        class_to_index: Dict[str, int],
        transform: Optional[Callable] = None,
    ) -> None:
        self.records: List[Dict[str, str]] = list(records)
        self.root = os.path.join(root, variant)
        self.transform = transform
        self.classes: List[str] = sorted(class_to_index, key=class_to_index.get)
        self.class_to_index = dict(class_to_index)
        missing = {r["class_name"] for r in self.records} - set(self.class_to_index)
        if missing:
            raise KeyError(f"manifest classes absent from the label map: {sorted(missing)[:5]}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image_root = record.get("root_override", self.root)
        path = os.path.join(image_root, record["path"])
        try:
            image = Image.open(path)
            image = image.convert("RGB")
        except FileNotFoundError as exc:
            raise ImageLoadError(f"image not found: {path}") from exc
        except (OSError, ValueError) as exc:
            raise ImageLoadError(f"cannot decode image {path}: {exc}") from exc
        if self.transform is not None:
            image = self.transform(image)
        label = self.class_to_index[record["class_name"]]
        return image, label
