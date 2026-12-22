"""MobileNetV3-Small fine-tuning on CPU, with checkpointing, early stopping and resume."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import data as image_data
from . import metrics


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 8
    head_lr: float = 1e-3
    finetune_lr: float = 3e-4
    weight_decay: float = 1e-4
    size: int = 224
    seed: int = 0
    num_workers: int = 0
    head_warmup_epochs: int = 1
    early_stop_patience: int = 2
    max_seconds: Optional[float] = None


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    from torchvision import models

    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def _predictions(model: nn.Module, loader: DataLoader,
                 tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, predictions), optionally averaging a horizontal-flip TTA.

    A leaf is not left-right oriented, so the flipped view is a valid second
    observation of the same class. Averaging the two logits reduces the variance
    that a cluttered background or an uneven illumination gradient introduces
    into a single forward pass.
    """
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            if tta:
                logits = 0.5 * (logits + model(torch.flip(images, dims=[3])))
            all_pred.extend(logits.argmax(dim=1).tolist())
            all_true.extend(labels.tolist())
    return np.asarray(all_true), np.asarray(all_pred)


def train(
    train_records,
    val_records,
    images_root: str,
    class_to_index: Dict[str, int],
    output_dir: str,
    config: TrainConfig | None = None,
    variant: str = "color",
    resume: bool = True,
    pretrained: bool = True,
) -> Dict[str, object]:
    """Fine-tune, selecting the epoch with the best validation macro F1.

    Progress is written to ``train_state.pt`` after every epoch. Passing
    ``config.max_seconds`` stops the run once that many seconds have elapsed and
    the next call continues from the stored epoch, which keeps a long CPU job
    inside a single short process.
    """
    config = config or TrainConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.set_num_threads(1)
    os.makedirs(output_dir, exist_ok=True)

    labels = sorted(class_to_index, key=class_to_index.get)
    train_set = image_data.ManifestDataset(
        train_records,
        images_root,
        variant,
        class_to_index,
        image_data.build_transforms(train=True, size=config.size),
    )
    val_set = image_data.ManifestDataset(
        val_records,
        images_root,
        variant,
        class_to_index,
        image_data.build_transforms(train=False, size=config.size),
    )
    train_loader = DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers
    )

    state_path = os.path.join(output_dir, "train_state.pt")
    history: List[Dict[str, float]] = []
    best_state = None
    best_val_macro_f1 = -1.0
    best_epoch = -1
    epochs_without_gain = 0
    start_epoch = 1
    previous_seconds = 0.0

    if resume and os.path.isfile(state_path):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        history = state["history"]
        best_state = state["best_state"]
        best_val_macro_f1 = state["best_val_macro_f1"]
        best_epoch = state["best_epoch"]
        epochs_without_gain = state["epochs_without_gain"]
        start_epoch = state["epoch"] + 1
        previous_seconds = state["train_seconds"]
        model = build_model(len(labels), pretrained=False)
        model.load_state_dict(state["model_state"])
        print(f"resuming at epoch {start_epoch} ({previous_seconds:.1f}s already spent)", flush=True)
    else:
        model = build_model(len(labels), pretrained=pretrained)

    criterion = nn.CrossEntropyLoss()
    started = time.time()
    completed = start_epoch > config.epochs
    stopped_early = epochs_without_gain >= config.early_stop_patience

    for epoch in range(start_epoch, config.epochs + 1):
        if stopped_early:
            completed = True
            break
        estimated_epoch = history[-1]["epoch_seconds"] if history else 0.0
        if (
            config.max_seconds is not None
            and epoch > start_epoch
            and time.time() - started + estimated_epoch > config.max_seconds
        ):
            print("per-process time budget reached; rerun to continue", flush=True)
            break

        in_warmup = epoch <= config.head_warmup_epochs
        _set_backbone_trainable(model, not in_warmup)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=config.head_lr if in_warmup else config.finetune_lr,
            weight_decay=config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, len(train_loader))
        )

        model.train()
        running_loss = 0.0
        seen = 0
        epoch_started = time.time()
        for images, targets in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item()) * images.size(0)
            seen += images.size(0)

        val_true, val_pred = _predictions(model, val_loader)
        val_metrics = metrics.summarise(val_true, val_pred, labels)
        entry = {
            "epoch": epoch,
            "phase": "head" if in_warmup else "finetune",
            "train_loss": running_loss / max(1, seen),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_seconds": time.time() - epoch_started,
        }
        history.append(entry)
        print(
            f"epoch {epoch} [{entry['phase']}] loss={entry['train_loss']:.4f} "
            f"val_acc={entry['val_accuracy']:.4f} val_macro_f1={entry['val_macro_f1']:.4f} "
            f"({entry['epoch_seconds']:.1f}s)",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_val_macro_f1 + 1e-6:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
        if epochs_without_gain >= config.early_stop_patience:
            print(f"early stop: no validation gain for {epochs_without_gain} epochs", flush=True)
            stopped_early = True

        total_seconds = previous_seconds + (time.time() - started)
        torch.save(
            {
                "model_state": model.state_dict(),
                "best_state": best_state,
                "history": history,
                "best_val_macro_f1": best_val_macro_f1,
                "best_epoch": best_epoch,
                "epochs_without_gain": epochs_without_gain,
                "epoch": epoch,
                "train_seconds": total_seconds,
            },
            state_path,
        )
        if epoch == config.epochs or stopped_early:
            completed = True

    elapsed = previous_seconds + (time.time() - started)
    if not completed:
        print(f"training incomplete: {len(history)}/{config.epochs} epochs, {elapsed:.1f}s so far", flush=True)
        return {
            "completed": False,
            "history": history,
            "train_seconds": elapsed,
            "checkpoint": state_path,
        }

    model.load_state_dict(best_state)
    checkpoint_path = os.path.join(output_dir, "mobilenet_v3_small.pt")
    torch.save(
        {
            "state_dict": best_state,
            "classes": labels,
            "size": config.size,
            "config": config.__dict__,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "history": history,
        },
        checkpoint_path,
    )
    with open(os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "history": history,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "train_seconds": elapsed,
                "config": config.__dict__,
                "train_images": len(train_set),
                "val_images": len(val_set),
            },
            handle,
            indent=2,
        )
    print(f"saved {checkpoint_path} (best epoch {best_epoch}, {elapsed:.1f}s)", flush=True)
    return {
        "completed": True,
        "checkpoint": checkpoint_path,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "train_seconds": elapsed,
        "model": model,
    }


def load_checkpoint(path: str, device: str = "cpu") -> tuple[nn.Module, Dict[str, object]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(payload["classes"]), pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def predict_records(
    model: nn.Module,
    records,
    images_root: str,
    class_to_index: Dict[str, int],
    size: int = 224,
    variant: str = "color",
    batch_size: int = 8,
    tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = image_data.ManifestDataset(
        records, images_root, variant, class_to_index, image_data.build_transforms(False, size)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return _predictions(model, loader, tta=tta)
