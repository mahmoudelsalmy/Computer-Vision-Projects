"""Density-map regression network.

A small fully convolutional network with an output stride of 4: one density
value per 4x4 block of input pixels, non-negative, integrated to a count. It is
deliberately small (about 0.1 M parameters) because training and inference here
run on one CPU core. It is not a multi-column network with a pretrained VGG
backbone, and it does not reach the accuracy of one; see the README results for
what it actually measures.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OUTPUT_STRIDE = 4


def _conv_block(in_channels: int, out_channels: int, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )


class DensityNet(nn.Module):
    """Fully convolutional density regressor with output stride 4."""

    def __init__(self, width: int = 16, stride: int = OUTPUT_STRIDE):
        super().__init__()
        if stride != 4:
            raise ValueError("DensityNet supports an output stride of 4")
        self.width = int(width)
        self.stride = int(stride)
        w = self.width
        self.features = nn.Sequential(
            _conv_block(3, w),
            _conv_block(w, w),
            nn.MaxPool2d(2),
            _conv_block(w, 2 * w),
            _conv_block(2 * w, 2 * w),
            nn.MaxPool2d(2),
            _conv_block(2 * w, 2 * w),
            _conv_block(2 * w, w),
        )
        self.head = nn.Conv2d(w, 1, kernel_size=1)
        # Start from a near-empty prediction. An untrained linear head emits
        # large positive values, and the first hundred steps are then spent
        # shrinking the map instead of learning where people are.
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (-h) % self.stride
        pad_w = (-w) % self.stride
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        # The head is linear: a ReLU or softplus output can settle at exactly
        # zero (or at its zero-point offset), where the gradient disappears and
        # the network never recovers. Non-negativity is enforced at inference.
        density = self.head(self.features(x))
        return density[:, :, : (h + pad_h) // self.stride, : (w + pad_w) // self.stride]

    def predict_count(self, x: torch.Tensor) -> torch.Tensor:
        """Integrate the predicted density map to a per-image count."""
        return self.forward(x).sum(dim=(1, 2, 3))


def preprocess_image(image_rgb: np.ndarray, stride: int = OUTPUT_STRIDE) -> torch.Tensor:
    """uint8 RGB image -> normalised ``(1, 3, H, W)`` float tensor.

    The image is padded (replicate) so its sides are a multiple of ``stride``.
    """
    image = np.asarray(image_rgb)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] == 4:
        image = image[:, :, :3]
    array = image.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    array = (array - mean) / std
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))[None]

    h, w = tensor.shape[-2:]
    pad_h, pad_w = (-h) % stride, (-w) % stride
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
    return tensor


@torch.no_grad()
def predict_density_map(
    model: DensityNet,
    image_rgb: np.ndarray,
    stride: int = OUTPUT_STRIDE,
    max_tile: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    """Density map at the model's native stride for a whole image.

    Images up to ``max_tile`` pixels on the long side go through in a single
    forward pass. Larger images are processed as overlapping tiles whose density
    maps are blended with a triangular window. Blending density maps (rather
    than counts) keeps the integral correct across the seams, and it bounds peak
    memory, which matters on a machine with 2 GB of RAM.
    """
    model.eval()
    height, width = image_rgb.shape[:2]
    out_h = int(np.ceil(height / stride))
    out_w = int(np.ceil(width / stride))

    if max(height, width) <= max_tile:
        tensor = preprocess_image(image_rgb, stride=stride)
        density = model(tensor)[0, 0].numpy()
        return np.maximum(density[:out_h, :out_w], 0.0)

    accumulator = np.zeros((out_h, out_w), dtype=np.float64)
    weights = np.zeros((out_h, out_w), dtype=np.float64)
    step = max(1, max_tile - overlap)
    for y0 in range(0, height, step):
        for x0 in range(0, width, step):
            tile = image_rgb[y0:y0 + max_tile, x0:x0 + max_tile]
            tile_h, tile_w = tile.shape[:2]
            tensor = preprocess_image(tile, stride=stride)
            tile_density = model(tensor)[0, 0].numpy()
            grid_h = int(np.ceil(tile_h / stride))
            grid_w = int(np.ceil(tile_w / stride))
            tile_density = tile_density[:grid_h, :grid_w]

            window_y = _triangular(grid_h)
            window_x = _triangular(grid_w)
            window = np.outer(window_y, window_x)

            gy0, gx0 = y0 // stride, x0 // stride
            gy1, gx1 = min(gy0 + grid_h, out_h), min(gx0 + grid_w, out_w)
            if gy1 <= gy0 or gx1 <= gx0:
                continue
            window = window[: gy1 - gy0, : gx1 - gx0]
            accumulator[gy0:gy1, gx0:gx1] += tile_density[: gy1 - gy0, : gx1 - gx0] * window
            weights[gy0:gy1, gx0:gx1] += window

    weights = np.maximum(weights, 1e-6)
    return np.maximum(accumulator / weights, 0.0)


def _triangular(size: int) -> np.ndarray:
    """Symmetric ramp that is 1 in the middle of a tile and tapers at its edges."""
    if size <= 2:
        return np.ones(size, dtype=np.float64)
    ramp = np.linspace(0.0, 1.0, size // 2 + 1)
    window = np.ones(size, dtype=np.float64)
    window[: ramp.shape[0]] = ramp
    window[-ramp.shape[0]:] = ramp[::-1]
    return np.clip(window, 0.05, 1.0)


@torch.no_grad()
def predict_count(
    model: DensityNet, image_rgb: np.ndarray, stride: int = OUTPUT_STRIDE
) -> float:
    """Predicted number of people in one image."""
    return float(predict_density_map(model, image_rgb, stride=stride).sum())


def save_model(model: DensityNet, path, config: dict) -> Path:
    """Save weights plus the configuration needed to rebuild the network.

    The configuration is stored as a JSON string so the checkpoint contains only
    tensors and plain scalars and can be reloaded with ``weights_only=True``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    full_config = {**config, "width": model.width, "stride": model.stride}
    payload = {
        "state_dict": model.state_dict(),
        "config_json": json.dumps(full_config),
    }
    torch.save(payload, path)
    return path


def load_model(path, map_location: str = "cpu") -> tuple[DensityNet, dict]:
    """Rebuild a :class:`DensityNet` from a checkpoint written by :func:`save_model`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if "config_json" in payload:
        config = json.loads(payload["config_json"])
    else:
        config = dict(payload.get("config", {}))
    model = DensityNet(width=int(config.get("width", 16)), stride=int(config.get("stride", OUTPUT_STRIDE)))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, config
