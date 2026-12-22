"""Dataset access and training crops for ShanghaiTech part A / part B.

The on-disk layout produced by ``scripts/fetch_dataset.py`` is::

    <root>/ShanghaiTech/part_A/train_data/images/IMG_1.jpg
    <root>/ShanghaiTech/part_A/train_data/ground-truth/GT_IMG_1.mat
    <root>/ShanghaiTech/part_A/test_data/...
    <root>/ShanghaiTech/part_B/train_data/...

Ground truth is a MATLAB struct ``image_info.location`` holding one ``(x, y)``
row per annotated head. Coordinates are in pixels of the matching image.

The dataset itself is not committed to the repository. See the README for the
licence position and ``scripts/fetch_dataset.py`` for how to obtain it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

SPLITS = {
    "part_A": ("train_data", "test_data"),
    "part_B": ("train_data", "test_data"),
}


@dataclass(frozen=True)
class Sample:
    image_path: Path
    gt_path: Path
    name: str


def _numeric_key(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return (int(digits) if digits else -1, path.stem)


def load_points(gt_path) -> np.ndarray:
    """Read head annotations from a ShanghaiTech ``.mat`` file.

    Returns an ``(N, 2)`` float64 array of ``(x, y)`` pixel coordinates, or an
    empty array when the annotation file holds no points.
    """
    mat = loadmat(str(gt_path))
    if "image_info" not in mat:
        raise ValueError(f"{gt_path} does not contain an image_info struct")
    location = mat["image_info"][0, 0]["location"][0, 0]
    points = np.asarray(location, dtype=np.float64)
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return points.reshape(-1, 2)


def list_split(root, part: str = "part_A", split: str = "train_data") -> list[Sample]:
    """List ``Sample`` records for one part and split, sorted by image number."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"dataset root not found: {root} (run scripts/fetch_dataset.py first)"
        )
    base = root / "ShanghaiTech" / part / split
    image_dir = base / "images"
    gt_dir = base / "ground-truth"
    if not image_dir.is_dir() or not gt_dir.is_dir():
        raise FileNotFoundError(
            f"expected {image_dir} and {gt_dir}; check the dataset layout"
        )

    samples = []
    for image_path in sorted(image_dir.glob("*.jpg"), key=_numeric_key):
        gt_path = gt_dir / f"GT_{image_path.stem}.mat"
        if not gt_path.is_file():
            raise FileNotFoundError(f"missing annotation file for {image_path.name}")
        samples.append(Sample(image_path, gt_path, image_path.stem))
    if not samples:
        raise FileNotFoundError(f"no images found under {image_dir}")
    return samples


def image_size(path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def load_image_rgb(path) -> np.ndarray:
    """Read an image as an RGB uint8 array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def choose_crop_origin(
    width: int, height: int, crop: int, points: np.ndarray,
    rng: np.random.Generator, density_aware: bool = False, candidates: int = 12,
) -> tuple[int, int]:
    """Choose a random crop, optionally preferring dense annotated regions."""
    max_x = max(0, int(width) - int(crop))
    max_y = max(0, int(height) - int(crop))

    def random_origin():
        x0 = int(rng.integers(0, max_x + 1)) if max_x else 0
        y0 = int(rng.integers(0, max_y + 1)) if max_y else 0
        return x0, y0

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not density_aware or pts.size == 0 or candidates <= 1:
        return random_origin()
    options = [random_origin() for _ in range(int(candidates))]
    counts = [
        int(((pts[:, 0] >= x0) & (pts[:, 0] < x0 + crop)
             & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + crop)).sum())
        for x0, y0 in options
    ]
    top_count = max(1, int(np.ceil(len(options) * 0.25)))
    preferred = np.argsort(np.asarray(counts))[::-1][:top_count]
    chosen = int(preferred[int(rng.integers(0, len(preferred)))])
    return options[chosen]


class CrowdCropDataset(torch.utils.data.Dataset):
    """Deterministic random crops with density targets.

    Crop positions, image order and flip decisions are drawn once from a seeded
    generator, so two runs with the same seed see exactly the same crops in the
    same order. Every item returns a normalised image tensor, a density target
    on the model's output grid, and the target count.
    """

    def __init__(
        self,
        samples: list[Sample],
        crop: int = 256,
        stride: int = 4,
        sigma: float = 4.0,
        num_crops: int = 600,
        seed: int = 0,
        augment: bool = True,
        density_aware: bool = False,
        density_candidates: int = 12,
    ):
        from density import points_to_density_map

        if crop % stride:
            raise ValueError("crop must be a multiple of the output stride")
        self.samples = list(samples)
        self.crop = int(crop)
        self.stride = int(stride)
        self.sigma = float(sigma)
        self.augment = bool(augment)
        self.density_aware = bool(density_aware)
        self.density_candidates = int(density_candidates)
        self._points_to_density_map = points_to_density_map
        self._points = {s.name: load_points(s.gt_path) for s in self.samples}
        self._sizes = {s.name: image_size(s.image_path) for s in self.samples}

        rng = np.random.default_rng(seed)
        order: list[int] = []
        while len(order) < num_crops:
            order.extend(int(i) for i in rng.permutation(len(self.samples)))
        self.specs = []
        for index in order[:num_crops]:
            width, height = self._sizes[self.samples[index].name]
            x0, y0 = choose_crop_origin(
                width, height, self.crop, self._points[self.samples[index].name],
                rng, density_aware=self.density_aware,
                candidates=self.density_candidates,
            )
            flip = bool(self.augment and rng.random() < 0.5)
            self.specs.append((index, x0, y0, flip))

    def __len__(self) -> int:
        return len(self.specs)

    def _load_crop(self, index: int, x0: int, y0: int) -> np.ndarray:
        sample = self.samples[index]
        image = load_image_rgb(sample.image_path)
        height, width = image.shape[:2]
        crop = self.crop
        if height < crop or width < crop:
            pad_bottom = max(0, crop - height)
            pad_right = max(0, crop - width)
            image = np.pad(
                image, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="reflect"
            )
        return image[y0:y0 + crop, x0:x0 + crop]

    def __getitem__(self, item: int):
        from model import IMAGENET_MEAN, IMAGENET_STD

        index, x0, y0, flip = self.specs[item]
        sample = self.samples[index]
        patch = self._load_crop(index, x0, y0)
        points = self._points[sample.name]

        inside = (
            (points[:, 0] >= x0)
            & (points[:, 0] < x0 + self.crop)
            & (points[:, 1] >= y0)
            & (points[:, 1] < y0 + self.crop)
        )
        local = points[inside] - np.array([x0, y0], dtype=np.float64)

        if flip:
            patch = patch[:, ::-1]
            if local.shape[0]:
                local = np.stack(
                    [self.crop - 1 - local[:, 0], local[:, 1]], axis=1
                )

        target = self._points_to_density_map(
            local / self.stride,
            self.crop // self.stride,
            self.crop // self.stride,
            sigma=self.sigma / self.stride,
        )

        array = patch.astype(np.float32) / 255.0
        array = (array - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
        return tensor, torch.from_numpy(target)[None], float(target.sum())


def split_train_val(
    samples: list[Sample], val_images: int = 40, seed: int = 0
) -> tuple[list[Sample], list[Sample]]:
    """Fixed-seed hold-out from the official training split."""
    if val_images <= 0:
        return list(samples), []
    if val_images >= len(samples):
        raise ValueError("val_images must be smaller than the training split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    val_index = set(int(i) for i in order[:val_images])
    train = [s for i, s in enumerate(samples) if i not in val_index]
    val = [s for i, s in enumerate(samples) if i in val_index]
    return train, val
