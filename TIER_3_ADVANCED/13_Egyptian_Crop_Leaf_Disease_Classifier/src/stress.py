"""Background and lighting stress sets, used to measure background bias.

PlantVillage photographs a single leaf against a uniform backdrop under fixed
studio lighting. A classifier can therefore score well by recognising the
backdrop instead of the disease. Two synthetic variants make that measurable:

``lighting``
    The original photograph with a random brightness, contrast and gamma change.
    The leaf stays on its own background, so a drop here means sensitivity to
    exposure rather than to background content.

``background``
    The leaf is cut out with the segmented mask and composited onto a patch of
    backdrop sampled from a different photograph, then given a random lighting
    change. A drop here means the classifier was relying on the backdrop.
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image, ImageFilter

from . import data as image_data

VARIANT_KINDS = ("lighting", "background")


def _random_lighting(image: np.ndarray, rng: random.Random) -> np.ndarray:
    array = image.astype(np.float32) / 255.0
    gamma = rng.uniform(0.6, 1.7)
    gain = rng.uniform(0.7, 1.3)
    offset = rng.uniform(-0.12, 0.12)
    array = np.clip(array, 1e-6, 1.0) ** gamma
    array = np.clip(array * gain + offset, 0.0, 1.0)
    return (array * 255.0).astype(np.uint8)


def collect_background_patches(
    records: Sequence[Dict[str, str]],
    images_root: str,
    rng: random.Random,
    max_sources: int = 60,
    patch: int = 64,
) -> List[np.ndarray]:
    """Sample backdrop crops from the non-leaf area of training photographs."""
    candidates = list(records)
    rng.shuffle(candidates)
    patches: List[np.ndarray] = []
    for record in candidates[: max_sources * 4]:
        if len(patches) >= max_sources:
            break
        seg_file = _segmented_file(images_root, record["path"])
        if seg_file is None:
            continue
        mask = image_data.leaf_mask(image_data.load_rgb(seg_file))
        background = ~mask
        height, width = background.shape
        if patch >= height or patch >= width:
            continue
        for _ in range(20):
            top = rng.randrange(0, height - patch)
            left = rng.randrange(0, width - patch)
            window = background[top : top + patch, left : left + patch]
            if window.mean() > 0.95:
                rgb = image_data.load_rgb(os.path.join(images_root, "color", record["path"]))
                patches.append(rgb[top : top + patch, left : left + patch].copy())
                break
    if not patches:
        raise RuntimeError("no background patches could be sampled")
    return patches


def _segmented_file(images_root: str, relative_path: str) -> str | None:
    from .classical import segmented_path

    return segmented_path(images_root, relative_path)


def _feathered_alpha(mask: np.ndarray) -> np.ndarray:
    alpha = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.5)
    )
    return np.asarray(alpha, dtype=np.float32) / 255.0


def build_variant_set(
    records: Sequence[Dict[str, str]],
    images_root: str,
    out_root: str,
    kind: str,
    seed: int = 7,
    patches: Sequence[np.ndarray] | None = None,
    variant: str = "color",
) -> List[Dict[str, str]]:
    """Write one stress rendering of ``records`` and return new manifest rows."""
    if kind not in VARIANT_KINDS:
        raise ValueError(f"kind must be one of {VARIANT_KINDS}")
    rng = random.Random(seed)

    if kind == "background" and not patches:
        raise ValueError("the background variant needs a patch bank")

    written: List[Dict[str, str]] = []
    skipped = 0
    for record in records:
        source = os.path.join(images_root, variant, record["path"])
        rgb = image_data.load_rgb(source)

        if kind == "background":
            seg_file = _segmented_file(images_root, record["path"])
            if seg_file is None:
                skipped += 1
                continue
            mask = image_data.leaf_mask(image_data.load_rgb(seg_file))
            if mask.mean() < 0.02:
                skipped += 1
                continue
            patch = patches[rng.randrange(len(patches))]
            backdrop = np.asarray(
                Image.fromarray(patch).resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
            )
            backdrop = _random_lighting(backdrop, rng)
            alpha = _feathered_alpha(mask)[..., None]
            composited = rgb.astype(np.float32) * alpha + backdrop.astype(np.float32) * (1.0 - alpha)
            image = _random_lighting(np.clip(composited, 0, 255).astype(np.uint8), rng)
        else:
            image = _random_lighting(rgb, rng)

        directory = os.path.dirname(record["path"])
        stem = os.path.splitext(os.path.basename(record["path"]))[0]
        relative = f"{directory}/{stem}.png"
        target = os.path.join(out_root, variant, relative)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        Image.fromarray(image).save(target, format="PNG", optimize=False)
        written.append(
            {
                "class_name": record["class_name"],
                "split": record["split"],
                "path": relative,
            }
        )

    if skipped:
        print(f"{kind} variant: skipped {skipped} images without a usable leaf mask", flush=True)
    if not written:
        raise RuntimeError(f"no {kind} stress images were written")
    return written
