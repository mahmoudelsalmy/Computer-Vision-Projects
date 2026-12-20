"""Train the Arabic character classifier on AHCD.

The official AHCD test split is left untouched here; it is used only by
``src/evaluate.py``. The official training split is divided into stratified
train/validation subsets with a fixed seed.

Training checkpoints after every epoch, so a long run can be split across
sessions: pass ``--time-budget`` to stop cleanly once the budget is nearly used
and ``--resume`` to continue from the saved checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import (
    NUM_CLASSES,
    AhcdDataset,
    class_mapping,
    discover,
    split_dir,
    stratified_split,
)
from .model import ArabicCharCNN, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AHCD character classifier")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "ahcd"),
                        help="directory holding the extracted AHCD train/test folders")
    parser.add_argument("--epochs", type=int, default=12, help="total epochs for this run")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models" / "arabic_char_cnn.pt"))
    parser.add_argument("--history", default=str(PROJECT_ROOT / "models" / "train_history.json"))
    parser.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="seconds after which to stop cleanly between epochs (0 = no limit)")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def evaluate_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            total_loss += float(criterion(logits, targets).item()) * targets.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += targets.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.num_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    train_samples = discover(split_dir(args.data_root, "train"))
    labels = [sample.label for sample in train_samples]
    train_idx, val_idx = stratified_split(labels, val_fraction=args.val_fraction, seed=args.seed)
    train_ds = AhcdDataset([train_samples[i] for i in train_idx], augment=True, seed=args.seed)
    val_ds = AhcdDataset([train_samples[i] for i in val_idx], augment=False, seed=args.seed)

    print(f"train samples: {len(train_ds)}  validation samples: {len(val_ds)}  classes: {NUM_CLASSES}")
    print(f"train class counts (first 5): {dict(list(train_ds.class_counts().items())[:5])}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = ArabicCharCNN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    history: List[dict] = []
    start_epoch = 0
    checkpoint_path = Path(args.checkpoint)
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"--resume given but no checkpoint at {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        state = payload.get("meta", {}).get("optimizer_state")
        if state is not None:
            optimizer.load_state_dict(state)
        start_epoch = int(payload.get("meta", {}).get("epoch", 0))
        history = list(payload.get("meta", {}).get("history", []))
        for _ in range(start_epoch):
            scheduler.step()
        print(f"resumed from {checkpoint_path} at epoch {start_epoch}")

    started = time.time()
    epoch_seconds: List[float] = [h["seconds"] for h in history if "seconds" in h]
    for epoch in range(start_epoch, args.epochs):
        if args.time_budget > 0 and epoch_seconds:
            estimate = float(np.mean(epoch_seconds[-3:]))
            if time.time() - started + estimate > args.time_budget:
                print(f"time budget reached after epoch {epoch}; rerun with --resume to continue")
                break

        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * targets.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += targets.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step()
        seconds = time.time() - epoch_start
        epoch_seconds.append(seconds)
        record = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "seconds": round(seconds, 2),
        }
        history.append(record)
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({seconds:.1f}s)"
        )

        save_checkpoint(
            checkpoint_path,
            model,
            meta={
                "epoch": epoch + 1,
                "history": history,
                "optimizer_state": optimizer.state_dict(),
                "seed": args.seed,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "val_fraction": args.val_fraction,
                "num_train": len(train_ds),
                "num_val": len(val_ds),
                "classes": class_mapping(),
            },
        )
        Path(args.history).parent.mkdir(parents=True, exist_ok=True)
        Path(args.history).write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    elapsed = time.time() - started
    print(f"finished {len(history)} epochs in {elapsed / 60.0:.1f} min; checkpoint at {checkpoint_path}")
    if history:
        best = max(history, key=lambda h: h["val_accuracy"])
        print(f"best validation accuracy: {best['val_accuracy']:.4f} at epoch {best['epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
