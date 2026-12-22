"""Train a density-map regressor on ShanghaiTech.

Two architectures are trainable here, selected with ``--arch``:

* ``scratch`` -- :class:`model.DensityNet`, the original from-scratch network.
  Kept so the comparison in the README can be reproduced.
* ``mobilenet`` -- :class:`model.MobileDensityNet`, an ImageNet-pretrained
  torchvision MobileNetV3 frontend with a small decoder and the same linear
  density head. The frontend is frozen unless ``--train-backbone`` is passed,
  because the data budget is a few hundred CPU steps over 260 images.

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
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from dataset import (
    CrowdCropDataset,
    list_split,
    load_image_rgb,
    load_points,
    split_train_val,
)
from metrics import count_metrics
from model import (
    BACKBONE_CHOICES,
    MobileDensityNet,
    build_model,
    predict_density_map,
    save_model,
)


def density_loss(pred, target, count_weight: float = 0.5, eps: float = 1.0):
    gt_count = target.sum(dim=(1, 2, 3))
    pred_count = pred.sum(dim=(1, 2, 3))
    map_term = ((pred - target).abs().flatten(1).sum(1) / (gt_count + eps)).mean()
    count_term = ((pred_count - gt_count).abs() / (gt_count + eps)).mean()
    return map_term + count_weight * count_term, map_term.detach(), count_term.detach()


def weights_fingerprint(url: str | None) -> dict:
    """Where the pretrained weights came from, and the SHA-256 of the file used.

    The file is the one torchvision downloaded into its own cache; hashing it
    records exactly which bytes the run started from, not just the URL.
    """
    if not url:
        return {}
    cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name
    info = {"weights_uri": url, "weights_file": str(cached)}
    if cached.is_file():
        digest = hashlib.sha256()
        with cached.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        info["weights_sha256"] = digest.hexdigest()
        info["weights_bytes"] = cached.stat().st_size
    return info


def parameter_groups(model, lr: float, backbone_lr: float) -> list[dict]:
    """Separate learning rates for the frozen frontend and the trained head."""
    if isinstance(model, MobileDensityNet) and model.train_backbone:
        backbone, head = [], []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            target = backbone if name.split(".")[0].startswith("stage") else head
            target.append(parameter)
        return [
            {"params": head, "lr": lr},
            {"params": backbone, "lr": backbone_lr},
        ]
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]


def evaluate_holdout(model, samples, stride: int, max_tile: int) -> dict:
    """Whole-image count error on the held-out training images.

    Crop-level MAE is a cheap progress signal but a poor selection criterion: a
    crop holds whatever it happened to include, and a model that emits the crop
    mean everywhere scores well on it while being no estimator at all. This
    measures the same quantity the test split measures, on images the model was
    not trained on.
    """
    model.eval()
    predicted, truth = [], []
    with torch.no_grad():
        for sample in samples:
            image = load_image_rgb(sample.image_path)
            density = predict_density_map(
                model, image, stride=stride, max_tile=max_tile
            )
            predicted.append(float(density.sum()))
            truth.append(float(load_points(sample.gt_path).shape[0]))
    model.train()
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if predicted.size == 0:
        return {"mae": float("nan"), "pearson_r": float("nan")}
    errors = predicted - truth
    correlation = float("nan")
    if predicted.size > 1 and predicted.std() > 0 and truth.std() > 0:
        correlation = float(np.corrcoef(predicted, truth)[0, 1])
    return {
        "mae": float(np.mean(np.abs(errors))),
        "bias": float(np.mean(errors)),
        "pearson_r": correlation,
        "mean_pred": float(predicted.mean()),
        "mean_true": float(truth.mean()),
        "n_images": int(predicted.size),
    }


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
    parser.add_argument("--tag", default=None,
                        help="file-name tag, defaults to <part>")
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None,
                        help="output stride; defaults to 4 for scratch, 8 for mobilenet")
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--arch", default="scratch", choices=["scratch", "mobilenet"])
    parser.add_argument("--width", type=int, default=16,
                        help="scratch architecture only")
    parser.add_argument("--backbone", default="mobilenet_v3_large",
                        choices=list(BACKBONE_CHOICES))
    parser.add_argument("--decoder-channels", type=int, default=64)
    parser.add_argument("--train-backbone", action="store_true",
                        help="backpropagate into the pretrained frontend")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="L2 penalty; the decoder overfits 260 images quickly")
    parser.add_argument("--holdout-every", type=int, default=0,
                        help="every N steps, score whole-image count MAE on the "
                             "held-out images and keep the best checkpoint")
    parser.add_argument("--holdout-tile", type=int, default=512)
    parser.add_argument("--backbone-lr", type=float, default=1e-4,
                        help="learning rate for the frontend when --train-backbone")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random-init the frontend instead of ImageNet weights")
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
    parser.add_argument("--density-aware-crops", action="store_true",
                        help="choose randomly among dense candidate crops in each training image")
    args = parser.parse_args(argv)
    if args.stride is None:
        args.stride = 8 if args.arch == "mobilenet" else 4
    if args.arch == "mobilenet" and args.stride != 8:
        parser.error("--arch mobilenet requires --stride 8")
    if args.arch == "scratch" and args.stride != 4:
        parser.error("--arch scratch requires --stride 4")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(False)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.part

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
        density_aware=args.density_aware_crops,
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

    architecture = {
        "arch": args.arch,
        "stride": args.stride,
        "width": args.width,
        "backbone": args.backbone,
        "decoder_channels": args.decoder_channels,
        "train_backbone": bool(args.train_backbone),
    }
    model = build_model(
        {**architecture, "pretrained": not args.no_pretrained},
        pretrained=not args.no_pretrained,
    )
    if isinstance(model, MobileDensityNet):
        # Checkpoint configs must rebuild the model with the same structure.
        architecture["train_backbone"] = model.train_backbone
    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"model: {parameter_count} parameters "
        f"({trainable_count} trainable), arch {args.arch}"
    )
    optimizer = torch.optim.Adam(
        parameter_groups(model, args.lr, args.backbone_lr),
        weight_decay=args.weight_decay,
    )

    start_step = 0
    history: list[dict] = []
    snapshot_path = out_dir / f"snapshot_{tag}.pt"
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
        group["initial_lr"] = group["lr"]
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
    best_holdout = {"mae": float("inf"), "step": -1, "state": None}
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

        if args.holdout_every and (step + 1) % args.holdout_every == 0:
            holdout = evaluate_holdout(
                model, val_samples, args.stride, args.holdout_tile
            )
            print(
                f"  holdout full-image MAE at step {step + 1}: {holdout['mae']:.2f} "
                f"(r {holdout['pearson_r']:.3f}, bias {holdout['bias']:+.1f})"
            )
            history.append(
                {"step": step + 1, "holdout": holdout,
                 "elapsed_s": round(time.time() - started, 1)}
            )
            if holdout["mae"] < best_holdout["mae"]:
                best_holdout = {
                    "mae": holdout["mae"],
                    "step": step + 1,
                    "state": {k: v.clone() for k, v in model.state_dict().items()},
                }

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
    selected_step = None
    if best_holdout["state"] is not None:
        model.load_state_dict(best_holdout["state"])
        selected_step = best_holdout["step"]
        print(
            f"keeping the checkpoint with the lowest holdout MAE: step "
            f"{selected_step}, MAE {best_holdout['mae']:.2f}"
        )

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
        "trainable_parameters": trainable_count,
        **architecture,
        **weights_fingerprint(model.weights_uri if isinstance(model, MobileDensityNet) else None),
        "val_crop_mae": round(final_val_mae, 3),
        "best_val_crop_mae": round(best["val_crop_mae"], 3)
        if np.isfinite(best["val_crop_mae"])
        else None,
        "best_step": best["step"],
        "holdout_every": args.holdout_every,
        "selected_step": selected_step,
        "selected_holdout_mae": (
            round(best_holdout["mae"], 3) if selected_step else None
        ),
        "weight_decay": args.weight_decay,
        "hardware": hardware_note(),
    }
    write_snapshot(step)
    checkpoint = save_model(model, out_dir / f"densitynet_{tag}.pt", config)
    log_path = out_dir / f"training_log_{tag}.json"
    log_path.write_text(
        json.dumps({"config": config, "history": history}, indent=2), encoding="utf-8"
    )
    print(f"saved checkpoint: {checkpoint}")
    print(f"saved training log: {log_path}")
    print(f"training time: {train_seconds:.1f}s for {step} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
