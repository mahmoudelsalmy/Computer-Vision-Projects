"""Density-map regression networks.

Two architectures, both fully convolutional and both ending in a linear density
head whose integral is the count:

* :class:`DensityNet` -- the from-scratch model. Output stride 4, about 31 k
  parameters, trained only on ShanghaiTech part A. It is kept because it is the
  measured comparison point for the pretrained model, not because it is good:
  its predictions compress toward the training mean.
* :class:`MobileDensityNet` -- the estimator. A torchvision ImageNet
  MobileNetV3 frontend (VGG16 in the CSRNet style was measured and rejected on
  CPU throughput, see ``docs/methodology.md``), a small top-down decoder that
  merges the stride-8/16/32 feature maps, and the same linear density head.
  Output stride 8.

Both take an RGB image tensor normalised with ImageNet statistics and return a
non-negative-at-readout density map at their native stride.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OUTPUT_STRIDE = 4
MOBILENET_STRIDE = 8

# Where to cut the torchvision MobileNetV3 feature stack, and how many channels
# come out of each cut. Stage boundaries are the stride transitions: the first
# slice ends at output stride 8, the second at 16, the third at 32.
_BACKBONES = {
    "mobilenet_v3_large": {
        "builder": mobilenet_v3_large,
        "weights": MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        "cuts": (7, 13, 17),
        "channels": (40, 112, 960),
    },
    "mobilenet_v3_small": {
        "builder": mobilenet_v3_small,
        "weights": MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "cuts": (3, 9, 13),
        "channels": (24, 48, 576),
    },
}

BACKBONE_CHOICES = tuple(_BACKBONES)


def _conv_block(in_channels: int, out_channels: int, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )


class DensityNet(nn.Module):
    """Fully convolutional density regressor with output stride 4."""

    arch = "scratch"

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

    def architecture(self) -> dict:
        """Constructor arguments, stored in the checkpoint so it can be rebuilt."""
        return {"arch": self.arch, "width": self.width, "stride": self.stride}


class MobileDensityNet(nn.Module):
    """Density regressor on an ImageNet-pretrained MobileNetV3 frontend.

    The frontend is cut into three stages at output strides 8, 16 and 32. A small
    top-down decoder merges them (1x1 lateral projections, nearest-neighbour
    upsampling, addition, then two 3x3 convolutions, the first dilated so the
    head sees context beyond its immediate neighbourhood), and a 1x1 linear head
    emits one density value per 8x8 block of input pixels.

    The frontend is frozen by default. With 260 training images and a few
    hundred CPU steps, backpropagating into four million pretrained parameters
    buys nothing and risks destroying the features that make the model work; the
    decoder and head are what the data has enough signal to fit. ``train_backbone``
    exists so the claim can be checked rather than asserted, and the measured
    comparison is in the README. BatchNorm in the frontend stays in eval mode
    either way: batch size 4 is far too small to estimate batch statistics.
    """

    arch = "mobilenet"

    def __init__(
        self,
        backbone: str = "mobilenet_v3_large",
        pretrained: bool = True,
        decoder_channels: int = 64,
        train_backbone: bool = False,
        stride: int = MOBILENET_STRIDE,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(
                f"unknown backbone {backbone!r}; choose from {sorted(_BACKBONES)}"
            )
        if stride != MOBILENET_STRIDE:
            raise ValueError("MobileDensityNet supports an output stride of 8")
        spec = _BACKBONES[backbone]
        weights = spec["weights"] if pretrained else None
        features = spec["builder"](weights=weights).features
        c8, c16, c32 = spec["channels"]
        cut8, cut16, cut32 = spec["cuts"]
        self.backbone_name = backbone
        self.pretrained = bool(pretrained)
        self.decoder_channels = int(decoder_channels)
        self.train_backbone = bool(train_backbone)
        self.stride = int(stride)
        self.weights_uri = str(spec["weights"].url) if pretrained else None

        self.stage8 = features[:cut8]
        self.stage16 = features[cut8:cut16]
        self.stage32 = features[cut16:cut32]
        channels = self.decoder_channels
        self.lateral8 = nn.Conv2d(c8, channels, 1)
        self.lateral16 = nn.Conv2d(c16, channels, 1)
        self.lateral32 = nn.Conv2d(c32, channels, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        # Linear head, as in the from-scratch model: a rectified output can sit
        # at exactly zero, where its gradient vanishes. Non-negativity is applied
        # when the map is read out.
        self.head = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._set_backbone_grad(self.train_backbone)
        # A freshly built module starts in training mode, where the frontend's
        # BatchNorm would use batch statistics (and fail outright on a
        # single-image batch). Fix the frontend in eval mode from the start so a
        # newly built model and a reloaded one produce identical predictions.
        for module in self._backbone_modules():
            module.eval()

    def _backbone_modules(self):
        return (self.stage8, self.stage16, self.stage32)

    def _set_backbone_grad(self, enabled: bool) -> None:
        for module in self._backbone_modules():
            for parameter in module.parameters():
                parameter.requires_grad_(enabled)

    def train(self, mode: bool = True):
        """Keep the frontend in eval mode so its BatchNorm uses frozen statistics."""
        super().train(mode)
        for module in self._backbone_modules():
            module.eval()
        return self

    def _frontend(self, x: torch.Tensor):
        if self.train_backbone:
            f8 = self.stage8(x)
            f16 = self.stage16(f8)
            f32 = self.stage32(f16)
        else:
            with torch.no_grad():
                f8 = self.stage8(x)
                f16 = self.stage16(f8)
                f32 = self.stage32(f16)
        return f8, f16, f32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (-h) % self.stride
        pad_w = (-w) % self.stride
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        f8, f16, f32 = self._frontend(x)
        p32 = self.lateral32(f32)
        p16 = self.lateral16(f16) + F.interpolate(
            p32, size=f16.shape[-2:], mode="nearest"
        )
        p8 = self.lateral8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="nearest")
        density = self.head(self.fuse(p8))
        return density[
            :, :, : (h + pad_h) // self.stride, : (w + pad_w) // self.stride
        ]

    def predict_count(self, x: torch.Tensor) -> torch.Tensor:
        """Integrate the predicted density map to a per-image count."""
        return self.forward(x).sum(dim=(1, 2, 3))

    def architecture(self) -> dict:
        """Constructor arguments, stored in the checkpoint so it can be rebuilt."""
        return {
            "arch": self.arch,
            "backbone": self.backbone_name,
            "decoder_channels": self.decoder_channels,
            "train_backbone": self.train_backbone,
            "stride": self.stride,
        }


def build_model(config: dict, pretrained: bool = False):
    """Rebuild a model from the configuration stored in a checkpoint."""
    arch = config.get("arch", "scratch")
    if arch == "scratch":
        return DensityNet(
            width=int(config.get("width", 16)),
            stride=int(config.get("stride", OUTPUT_STRIDE)),
        )
    if arch == "mobilenet":
        return MobileDensityNet(
            backbone=config.get("backbone", "mobilenet_v3_large"),
            pretrained=pretrained,
            decoder_channels=int(config.get("decoder_channels", 64)),
            train_backbone=bool(config.get("train_backbone", False)),
            stride=int(config.get("stride", MOBILENET_STRIDE)),
        )
    raise ValueError(f"unknown architecture {arch!r}")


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


def save_model(model, path, config: dict) -> Path:
    """Save weights plus the configuration needed to rebuild the network.

    The configuration is stored as a JSON string so the checkpoint contains only
    tensors and plain scalars and can be reloaded with ``weights_only=True``.
    The architecture's own constructor arguments are merged in, so a checkpoint
    of either model rebuilds itself without extra bookkeeping.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    full_config = {**config, **model.architecture()}
    payload = {
        "state_dict": model.state_dict(),
        "config_json": json.dumps(full_config),
    }
    torch.save(payload, path)
    return path


def load_model(path, map_location: str = "cpu"):
    """Rebuild a model from a checkpoint written by :func:`save_model`.

    Weights always come from the checkpoint, never from a download: a checkpoint
    of the pretrained model loads and runs offline.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if "config_json" in payload:
        config = json.loads(payload["config_json"])
    else:
        config = dict(payload.get("config", {}))
    model = build_model(config, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, config
