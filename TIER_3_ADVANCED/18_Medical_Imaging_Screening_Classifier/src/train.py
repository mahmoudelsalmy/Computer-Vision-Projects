"""Train ResNet-18 on the grouped split, with a wall-clock budget and resumable state.

The training run is chunked: pass `--max-seconds` and the script stops at the
next step boundary after that budget, writing `checkpoint.pt` with the epoch,
the step inside the epoch and the optimiser state. Re-running the same command
continues where it stopped, so a slow CPU box can train the model across many
short invocations without losing work.

Batch order for an epoch is a fixed permutation derived from (seed, epoch), and
the checkpoint stores the step index, so a resumed run reproduces exactly the
order the uninterrupted run would have used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import SubsetRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import ChestXrayDataset, class_counts, inverse_frequency_weights, make_loader  # noqa: E402
from metrics import binary_metrics, roc_auc  # noqa: E402
from model import build_model, save_model  # noqa: E402
from splits import load_split  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def epoch_permutation(size: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.RandomState(seed * 1000 + epoch).permutation(size)


def learning_rate_at(step: int, total_steps: int, base_lr: float, warmup_steps: int = 20) -> float:
    """Short linear warm-up, then cosine decay to 2% of the base rate."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def predict(model: nn.Module, loader, device: str = "cpu"):
    model.eval()
    labels: List[int] = []
    probs: List[float] = []
    valid_flags: List[bool] = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        probs.extend(torch.softmax(logits, dim=1)[:, 1].tolist())
        labels.extend(batch["label"].tolist())
        valid_flags.extend(batch["valid"].tolist())
    return labels, probs, valid_flags


def evaluate_split(model: nn.Module, dataset, batch_size: int) -> Dict[str, Optional[float]]:
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False)
    labels, probs, valid = predict(model, loader)
    kept = [(label, prob) for label, prob, ok in zip(labels, probs, valid) if ok]
    if not kept:
        raise RuntimeError("no readable images in evaluation split")
    y_true = [label for label, _ in kept]
    y_score = [prob for _, prob in kept]
    metrics = binary_metrics(y_true, y_score, 0.5)
    metrics["skipped_unreadable"] = len(labels) - len(kept)
    return metrics


def train(args) -> int:
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = "cpu"

    split_data = load_split(args.splits)
    data_root = args.data_root or split_data["data_root"]
    records = split_data["splits"]
    class_names = split_data.get("class_names", ["NORMAL", "PNEUMONIA"])

    train_records = records["train"]
    val_records = records["val"]
    train_counts = class_counts(train_records, num_classes=len(class_names))
    weights = inverse_frequency_weights(train_counts)

    train_dataset = ChestXrayDataset(data_root, train_records, image_size=args.image_size, train=True)
    val_dataset = ChestXrayDataset(data_root, val_records, image_size=args.image_size, train=False)

    model = build_model(num_classes=len(class_names), pretrained=not args.no_pretrained)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if args.class_weights else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(args.out_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.out_dir, "checkpoint.pt")
    model_path = os.path.join(args.out_dir, "model.pt")

    batches_per_epoch = math.ceil(len(train_records) / args.batch_size)
    total_steps = batches_per_epoch * args.epochs

    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "history": [], "elapsed_seconds": 0.0}
    if os.path.exists(checkpoint_path) and not args.restart:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        print(f"resumed from {checkpoint_path}: epoch {state['epoch']} step {state['step_in_epoch']}", flush=True)

    started = time.time()
    deadline = started + args.max_seconds if args.max_seconds else None
    interrupted = False

    while state["epoch"] < args.epochs and not interrupted:
        epoch = state["epoch"]
        permutation = epoch_permutation(len(train_records), args.seed, epoch)
        start_index = state["step_in_epoch"] * args.batch_size
        sampler = SubsetRandomSampler(permutation[start_index:].tolist())
        loader = make_loader(train_dataset, args.batch_size, sampler=sampler)

        model.train()
        running_loss = 0.0
        steps_this_chunk = 0
        for offset, batch in enumerate(loader):
            step_in_epoch = state["step_in_epoch"] + offset
            lr = learning_rate_at(state["global_step"], total_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            steps_this_chunk += 1
            state["global_step"] += 1

            if deadline is not None and time.time() >= deadline:
                state["step_in_epoch"] = step_in_epoch + 1
                state["elapsed_seconds"] += time.time() - started
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, checkpoint_path)
                print(
                    f"PAUSED at epoch {state['epoch'] + 1}/{args.epochs} step {state['step_in_epoch']}/{batches_per_epoch} "
                    f"global_step={state['global_step']} last_loss={float(loss.item()):.4f}",
                    flush=True,
                )
                interrupted = True
                break

        if interrupted:
            break

        train_loss = running_loss / max(1, steps_this_chunk)
        val_metrics = evaluate_split(model, val_dataset, args.batch_size)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": None,
            "val_accuracy": val_metrics["accuracy"],
            "val_auc": val_metrics["roc_auc"],
            "val_sensitivity": val_metrics["sensitivity"],
            "val_specificity": val_metrics["specificity"],
            "lr": lr,
        }
        state["history"].append(record)
        state["epoch"] = epoch + 1
        state["step_in_epoch"] = 0
        print(
            f"epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.4f} "
            f"val_acc={record['val_accuracy']:.4f} val_auc={record['val_auc']:.4f} "
            f"val_sens={record['val_sensitivity']:.4f} val_spec={record['val_specificity']:.4f} "
            f"lr={lr:.2e}",
            flush=True,
        )
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, checkpoint_path)

    if state["epoch"] >= args.epochs:
        state["elapsed_seconds"] += time.time() - started
        meta = {
            "num_classes": len(class_names),
            "class_names": class_names,
            "image_size": args.image_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "class_weights": weights.tolist() if args.class_weights else None,
            "train_counts": train_counts,
            "val_counts": class_counts(val_records, num_classes=len(class_names)),
            "seed": args.seed,
            "history": state["history"],
            "training_seconds": state["elapsed_seconds"],
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        }
        save_model(model_path, model, meta)
        with open(os.path.join(args.out_dir, "training_history.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        print(f"training complete: wrote {model_path} after {state['elapsed_seconds'] / 60:.1f} min of training", flush=True)
        return 0

    print("training not finished; re-run the same command to continue", flush=True)
    return 3


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the screening classifier.")
    parser.add_argument("--splits", default="data/output/splits.json")
    parser.add_argument("--data-root", default=None, help="override the data root stored in the split file")
    parser.add_argument("--out-dir", default="data/output/run")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=0, help="0 = no budget")
    parser.add_argument("--class-weights", action="store_true", default=True)
    parser.add_argument("--no-class-weights", dest="class_weights", action="store_false")
    parser.add_argument("--no-pretrained", action="store_true", help="random initialisation (used by tests)")
    parser.add_argument("--restart", action="store_true", help="ignore an existing checkpoint")
    return train(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
