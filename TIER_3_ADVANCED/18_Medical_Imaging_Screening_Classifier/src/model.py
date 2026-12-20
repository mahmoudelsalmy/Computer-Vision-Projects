"""Model construction and checkpoint I/O.

A torchvision ResNet-18 with ImageNet initialisation, a two-output head, and a
metadata sidecar so an evaluation run can never load weights built for a
different input size or class order.
"""

from __future__ import annotations

import os
from typing import Dict

import torch
from torch import nn
from torchvision import models

CHECKPOINT_VERSION = 1


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_model(path: str, model: nn.Module, meta: Dict[str, object]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "arch": "resnet18",
        "state_dict": model.state_dict(),
        "meta": dict(meta),
    }
    torch.save(payload, path)
    return path


def load_model(path: str, map_location: str = "cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version: {payload.get('version')!r}")
    meta = payload.get("meta", {})
    num_classes = int(meta.get("num_classes", 2))
    model = build_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, meta
