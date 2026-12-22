"""Train the face-crop classifier.

Training is CPU-only, single-threaded and bounded by a wall-clock budget so the
run finishes in a predictable time. The best checkpoint by validation AUC is
kept. Progress is written to a state file after every epoch, so a run that is
interrupted can be resumed with ``--resume`` without losing completed epochs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as model_lib


def _load_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return data["X"], data["y"]


def _batch_tensor(
    x: np.ndarray,
    index: np.ndarray,
    train: bool,
    generator: torch.Generator,
    input_size: int = 0,
    robust_augment: bool = False,
) -> torch.Tensor:
    batch = x[index].astype(np.float32) / 255.0
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()
    if input_size and input_size != tensor.shape[-1]:
        tensor = F.interpolate(tensor, size=(input_size, input_size), mode="area")
    if train:
        if torch.rand(1, generator=generator).item() < 0.5:
            tensor = torch.flip(tensor, dims=[3])
        gain = 0.9 + 0.2 * torch.rand(len(index), 1, 1, 1, generator=generator)
        tensor = (tensor * gain).clamp(0.0, 1.0)
        if robust_augment:
            original_size = tensor.shape[-2:]
            scale = 0.55 + 0.40 * torch.rand(1, generator=generator).item()
            reduced = tuple(max(8, int(round(size * scale))) for size in original_size)
            tensor = F.interpolate(tensor, size=reduced, mode="bilinear", align_corners=False)
            tensor = F.interpolate(tensor, size=original_size, mode="bilinear", align_corners=False)
            if torch.rand(1, generator=generator).item() < 0.5:
                tensor = F.avg_pool2d(F.pad(tensor, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
            levels = int(torch.randint(32, 128, (1,), generator=generator).item())
            tensor = torch.round(tensor * (levels - 1)) / float(levels - 1)
            noise = torch.randn(tensor.shape, generator=generator) * (
                0.003 + 0.012 * torch.rand(1, generator=generator).item()
            )
            tensor = (tensor + noise).clamp(0.0, 1.0)
    return (tensor - 0.5) / 0.5


@torch.no_grad()
def evaluate_split(
    net: nn.Module, x: np.ndarray, y: np.ndarray, batch_size: int = 64, input_size: int = 0
) -> Tuple[np.ndarray, float, float]:
    net.eval()
    probs: List[np.ndarray] = []
    generator = torch.Generator().manual_seed(0)
    for start in range(0, len(x), batch_size):
        index = np.arange(start, min(start + batch_size, len(x)))
        tensor = _batch_tensor(x, index, False, generator, input_size)
        probs.append(torch.softmax(net(tensor), dim=1)[:, 1].numpy())
    probabilities = np.concatenate(probs) if probs else np.zeros(0)
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = float((predictions == y).mean()) if len(y) else 0.0
    loss = float(
        -np.mean(y * np.log(probabilities + 1e-9) + (1 - y) * np.log(1 - probabilities + 1e-9))
    ) if len(y) else 0.0
    return probabilities, accuracy, loss


def _auc(y: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, probabilities))


def train(
    data_dir: str,
    out_path: str,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 7,
    input_size: int = 64,
    per_call_budget: float = 85.0,
    total_budget: float = 420.0,
    resume: bool = True,
    robust_augment: bool = False,
) -> Dict[str, object]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train, y_train = _load_npz(os.path.join(data_dir, "stills_train_swap_alpha.npz"))
    x_val, y_val = _load_npz(os.path.join(data_dir, "stills_val_swap_alpha.npz"))

    net = model_lib.SmallFaceNet(input_size=input_size or x_train.shape[1])
    input_size = net.input_size
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "training_state.pt")

    history: List[Dict[str, float]] = []
    best_auc = -1.0
    best_state = None
    start_epoch = 1
    elapsed_before = 0.0

    if resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_auc = state["best_auc"]
        best_state = state["best_state"]
        start_epoch = state["epoch"] + 1
        elapsed_before = state["elapsed"]
        print(f"[train] resuming at epoch {start_epoch}", flush=True)

    call_started = time.time()
    stop = False
    for epoch in range(start_epoch, epochs + 1):
        net.train()
        order = np.random.permutation(len(x_train))
        running_loss = 0.0
        correct = 0
        seen = 0
        epoch_start = time.time()
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            if len(index) < 2:
                continue
            tensor = _batch_tensor(
                x_train, index, True, generator, input_size,
                robust_augment=robust_augment,
            )
            target = torch.from_numpy(y_train[index].astype(np.int64))
            optimizer.zero_grad()
            logits = net(tensor)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(index)
            correct += int((logits.detach().argmax(1) == target).sum())
            seen += len(index)
            if time.time() - call_started > per_call_budget:
                stop = True
                break
        scheduler.step()

        val_probs, val_acc, val_loss = evaluate_split(net, x_val, y_val, input_size=input_size)
        val_auc = _auc(y_val, val_probs)
        elapsed_total = elapsed_before + (time.time() - call_started)
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, seen), 4),
            "train_accuracy": round(correct / max(1, seen), 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_auc": round(val_auc, 4),
            "epoch_seconds": round(time.time() - epoch_start, 1),
            "elapsed_seconds": round(elapsed_total, 1),
            "partial_epoch": bool(stop),
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

        torch.save(
            {
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_auc": best_auc,
                "best_state": best_state,
                "epoch": epoch,
                "elapsed": elapsed_total,
            },
            state_path,
        )
        if stop or elapsed_total > total_budget:
            break
        if time.time() - call_started > per_call_budget:
            break

    done = history and history[-1]["epoch"] >= epochs
    if done and best_state is not None:
        net.load_state_dict(best_state)
        meta = {
            "train_size": int(len(x_train)),
            "val_size": int(len(x_val)),
            "epochs_requested": epochs,
            "epochs_run": len(history),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "robust_augment": bool(robust_augment),
            "seed": seed,
            "training_seconds": round(history[-1]["elapsed_seconds"], 1),
            "best_val_auc": best_auc,
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "history": history,
        }
        model_lib.save_checkpoint(net, out_path, net.config(), meta)
        with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        print(f"[train] finished: {out_path}", flush=True)
    else:
        print(f"[train] checkpoint pending; last epoch {history[-1]['epoch'] if history else 0}", flush=True)
    return {"done": bool(done), "epochs": len(history)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/generated")
    parser.add_argument("--out", default="models/face_classifier.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--per-call-budget", type=float, default=85.0)
    parser.add_argument("--total-budget", type=float, default=420.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--robust-augment", action="store_true",
                        help="apply random down/up-sampling, mild blur, quantisation and sensor noise during training")
    args = parser.parse_args(argv)
    train(
        data_dir=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        input_size=args.input_size,
        per_call_budget=args.per_call_budget,
        total_budget=args.total_budget,
        resume=not args.no_resume,
        robust_augment=args.robust_augment,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
