"""Train the density-map regressor on ShanghaiTech.

Design decisions that matter for reproducing a number:

* The official part A / part B split is used as shipped. A fixed-seed hold-out
  of ``--val-images`` images is taken from the official training split for model
  selection; the official test split is never seen during training or selection.
* Crop positions, image order and flips are generated once from ``--seed``, so a
  run is reproducible on the same machine.
* Training stops after a fixed number of optimisation steps, not after an
  epoch count, because that is what fits the CPU time budget. ``--steps`` is
  recorded in the checkpoint and the log.

The loss is a sum of two terms, both normalised per image so that a crop with
five people counts as much as a crop with five hundred:

* L1 distance between predicted and target density maps, divided by the target
  count;
* L1 distance between the integrated count and the target count, again relative
  to the target count.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from dataset import CrowdCropDataset, list_split, split_train_val
from metrics import count_metrics
from model import DensityNet, save_model


def density_loss(pred, target, count_weight: float = 0.5, eps: float = 1.0):
    gt_count = target.sum(dim=(1, 2, 3))
    pred_count = pred.sum(dim=(1, 2, 3))
    map_term = ((pred - target).abs().flatten(1).sum(1) / (gt_count + eps)).mean()
    count_term = ((pred_count - gt_count).abs() / (gt_count + eps)).mean()
    return map_term + count_weight * count_term, map_term.detach(), count_term.detach()


def hardware_note() -> dict:
    total_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
    except OSError:
        pass
    return {
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cpu_model": platform.processor() or platform.machine(),
        "mem_total_gb": round(total_kb / 1024 / 1024, 2) if total_kb else None,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/input")
    parser.add_argument("--part", default="part_A", choices=["part_A", "part_B"])
    parser.add_argument("--out", default="docs/results")
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-images", type=int, default=40)
    parser.add_argument("--val-crops", type=int, default=24)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="stop early after this many seconds (0 = no limit)")
    parser.add_argument("--save-every", type=int, default=200,
                        help="write a resumable snapshot every N steps")
    parser.add_argument("--resume", default=None,
                        help="snapshot to continue from (same seed and crop settings)")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(False)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = list_split(args.data_root, args.part, "train_data")
    train_samples, val_samples = split_train_val(
        train_samples, val_images=args.val_images, seed=args.seed
    )
    print(
        f"{args.part}: {len(train_samples)} training images, "
        f"{len(val_samples)} validation images, seed {args.seed}"
    )

    dataset = CrowdCropDataset(
        train_samples,
        crop=args.crop,
        stride=args.stride,
        sigma=args.sigma,
        num_crops=args.steps * args.batch_size,
        seed=args.seed,
        augment=True,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    val_set = CrowdCropDataset(
        val_samples,
        crop=args.crop,
        stride=args.stride,
        sigma=args.sigma,
        num_crops=max(args.val_crops, len(val_samples)),
        seed=args.seed + 1,
        augment=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = DensityNet(width=args.width, stride=args.stride)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"model: {parameter_count} parameters")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_step = 0
    history: list[dict] = []
    snapshot_path = out_dir / f"snapshot_{args.part}.pt"
    if args.resume and Path(args.resume).is_file():
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload["step"])
        history = list(payload.get("history", []))
        print(f"resumed from {args.resume} at step {start_step}")

    # The scheduler is built after the optimizer state is restored, so the
    # learning rate follows this run's schedule rather than the restored value.
    for group in optimizer.param_groups:
        group["lr"] = args.lr
        group["initial_lr"] = args.lr
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.steps)
    )
    for _ in range(start_step):
        scheduler.step()

    def write_snapshot(step_number: int) -> None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step_number,
                "history": history,
                "config": {**vars(args), "parameters": parameter_count},
            },
            snapshot_path,
        )

    def evaluate_crops() -> float:
        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for images, density, counts in val_loader:
                pred = model(images).sum(dim=(1, 2, 3))
                predictions.extend(pred.tolist())
                targets.extend(counts.tolist())
        model.train()
        return float(np.mean(np.abs(np.array(predictions) - np.array(targets))))

    best = {"val_crop_mae": float("inf"), "step": -1}
    started = time.time()
    model.train()
    step = start_step
    for images, density, _counts in loader:
        if step >= args.steps:
            break
        if step < start_step:
            continue
        pred = model(images)
        loss, map_term, count_term = density_loss(pred, density)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - started
            print(
                f"step {step:4d} loss {loss.item():.4f} "
                f"map {map_term.item():.4f} count {count_term.item():.4f} "
                f"lr {scheduler.get_last_lr()[0]:.2e} elapsed {elapsed:.0f}s"
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.item()),
                    "map_term": float(map_term.item()),
                    "count_term": float(count_term.item()),
                    "lr": float(scheduler.get_last_lr()[0]),
                    "elapsed_s": round(elapsed, 1),
                }
            )

        if args.val_every and (step + 1) % args.val_every == 0:
            val_mae = evaluate_crops()
            print(f"  validation crop count MAE at step {step + 1}: {val_mae:.2f}")
            history.append(
                {"step": step + 1, "val_crop_mae": val_mae,
                 "elapsed_s": round(time.time() - started, 1)}
            )
            if val_mae < best["val_crop_mae"]:
                best = {"val_crop_mae": val_mae, "step": step + 1}

        step += 1
        if args.save_every and step % args.save_every == 0:
            write_snapshot(step)
            print(f"  snapshot at step {step}")
        if args.max_seconds and time.time() - started > args.max_seconds:
            print(f"stopping early after {args.max_seconds:.0f}s budget")
            break

    train_seconds = time.time() - started
    final_val_mae = evaluate_crops()

    config = {
        "part": args.part,
        "crop": args.crop,
        "stride": args.stride,
        "sigma": args.sigma,
        "width": args.width,
        "batch_size": args.batch_size,
        "steps_completed": step,
        "lr": args.lr,
        "seed": args.seed,
        "val_images": args.val_images,
        "train_images": len(train_samples),
        "train_seconds": round(train_seconds, 1),
        "parameters": parameter_count,
        "val_crop_mae": round(final_val_mae, 3),
        "best_val_crop_mae": round(best["val_crop_mae"], 3)
        if np.isfinite(best["val_crop_mae"])
        else None,
        "best_step": best["step"],
        "hardware": hardware_note(),
    }
    write_snapshot(step)
    checkpoint = save_model(model, out_dir / f"densitynet_{args.part}.pt", config)
    log_path = out_dir / f"training_log_{args.part}.json"
    log_path.write_text(
        json.dumps({"config": config, "history": history}, indent=2), encoding="utf-8"
    )
    print(f"saved checkpoint: {checkpoint}")
    print(f"saved training log: {log_path}")
    print(f"training time: {train_seconds:.1f}s for {step} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
