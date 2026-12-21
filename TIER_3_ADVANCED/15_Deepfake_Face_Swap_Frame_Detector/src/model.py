"""A small convolutional classifier for 96x96 face crops.

The network has four convolutional blocks (16, 32, 64 and 128 channels), each
with two 3x3 convolutions, then global average pooling and a single linear
layer, for 294,258 parameters. It is
deliberately small: the project is trained on one CPU core inside a fixed time
budget, and a compact model makes the cross-generator transfer result easier to
interpret than a large pretrained backbone would.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import torch
import torch.nn as nn

DEFAULT_INPUT_SIZE = 96
DEFAULT_WIDTH = (16, 32, 64, 128)
CLASS_NAMES = ("real", "manipulated")


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallFaceNet(nn.Module):
    """Binary classifier over face crops; logits are returned as a 2-column tensor."""

    def __init__(
        self,
        input_size: int = DEFAULT_INPUT_SIZE,
        width: Tuple[int, ...] = DEFAULT_WIDTH,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        blocks = []
        channels = 3
        for out_channels in width:
            blocks.append(_block(channels, out_channels))
            channels = out_channels
        self.input_size = int(input_size)
        self.width = tuple(int(w) for w in width)
        self.dropout_p = float(dropout)
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(self.dropout_p)
        self.classifier = nn.Linear(channels, len(CLASS_NAMES))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the last convolutional feature map (used for Grad-CAM)."""
        return self.blocks(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat).flatten(1)
        return self.classifier(self.dropout(pooled))

    def config(self) -> Dict:
        return {
            "input_size": self.input_size,
            "width": list(self.width),
            "dropout": self.dropout_p,
        }


def build_model(config: Dict) -> SmallFaceNet:
    return SmallFaceNet(
        input_size=config.get("input_size", DEFAULT_INPUT_SIZE),
        width=tuple(config.get("width", DEFAULT_WIDTH)),
        dropout=config.get("dropout", 0.3),
    )


def save_checkpoint(
    model: SmallFaceNet, path: str, config: Dict, meta: Dict
) -> None:
    """Save weights to ``path`` and config/meta to ``path + '.json'``."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    torch.save(model.state_dict(), path)
    with open(path + ".json", "w", encoding="utf-8") as handle:
        json.dump({"config": config, "meta": meta}, handle, indent=2, sort_keys=True)


def load_checkpoint(path: str) -> Tuple[SmallFaceNet, Dict, Dict]:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    sidecar = path + ".json"
    if not os.path.exists(sidecar):
        raise FileNotFoundError(f"Checkpoint metadata not found: {sidecar}")
    with open(sidecar, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    model = build_model(payload["config"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, payload["config"], payload.get("meta", {})


@torch.no_grad()
def predict_batch(model: SmallFaceNet, batch: torch.Tensor) -> torch.Tensor:
    """Return the probability of the manipulated class for a batch of crops."""
    model.eval()
    logits = model(batch)
    return torch.softmax(logits, dim=1)[:, 1]
