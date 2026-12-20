"""Convolutional classifier for isolated Arabic characters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from .dataset import NUM_CLASSES, class_mapping

INPUT_SIZE = 32


class ArabicCharCNN(nn.Module):
    """Three-stage convolutional network for 32x32 single-channel glyphs."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (INPUT_SIZE // 8) * (INPUT_SIZE // 8), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    meta: Dict[str, Any] | None = None,
) -> Path:
    """Save weights together with the class mapping so the model is self-describing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "classes": class_mapping(),
        "input_size": INPUT_SIZE,
        "architecture": "ArabicCharCNN",
        "meta": meta or {},
    }
    torch.save(payload, path)
    return path


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[ArabicCharCNN, List[dict]]:
    """Load a checkpoint and return the model in eval mode plus its class mapping."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    classes = payload.get("classes")
    if not classes:
        raise ValueError(f"checkpoint {path} has no class mapping")
    model = ArabicCharCNN(num_classes=len(classes))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, classes
