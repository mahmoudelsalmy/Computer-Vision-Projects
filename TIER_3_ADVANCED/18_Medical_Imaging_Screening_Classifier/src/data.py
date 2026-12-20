"""Dataset and transforms.

The loader is deliberately defensive: a corrupt or unreadable file returns a
zero tensor plus `valid=False` instead of raising, so a single bad image cannot
abort a training or evaluation run. Callers report how many files were skipped.
"""

from __future__ import annotations

import os
from typing import Dict, List, Sequence

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool):
    """Training uses mild geometric augmentation only.

    Horizontal flips are left out on purpose: a chest radiograph has laterality,
    and flipping would change the anatomical meaning of the image. Colour jitter
    is unnecessary because the images are single-channel.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ChestXrayDataset(Dataset):
    """ImageFolder-style dataset driven by the records of a saved split file."""

    def __init__(self, data_root: str, records: Sequence[Dict[str, object]], image_size: int = 160, train: bool = False):
        self.data_root = data_root
        self.records = list(records)
        self.image_size = image_size
        self.transform = build_transforms(image_size, train)

    def __len__(self) -> int:
        return len(self.records)

    def path_of(self, index: int) -> str:
        return os.path.join(self.data_root, str(self.records[index]["path"]))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        label = int(record["label"])  # type: ignore[arg-type]
        try:
            with Image.open(self.path_of(index)) as image:
                image.load()
                tensor = self.transform(image.convert("RGB"))
            valid = True
        except (OSError, ValueError, UnidentifiedImageError):
            tensor = torch.zeros(3, self.image_size, self.image_size)
            valid = False
        return {
            "image": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "index": torch.tensor(index, dtype=torch.long),
            "valid": torch.tensor(valid, dtype=torch.bool),
        }


def make_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    sampler=None,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )


def class_counts(records: Sequence[Dict[str, object]], num_classes: int = 2) -> List[int]:
    counts = [0] * num_classes
    for record in records:
        counts[int(record["label"])] += 1  # type: ignore[arg-type]
    return counts


def inverse_frequency_weights(counts: Sequence[int]) -> torch.Tensor:
    """Class weights inversely proportional to frequency, normalised to mean 1."""
    total = float(sum(counts))
    weights = [total / (len(counts) * count) if count else 0.0 for count in counts]
    mean = sum(weights) / len(weights)
    return torch.tensor([weight / mean for weight in weights], dtype=torch.float32)
