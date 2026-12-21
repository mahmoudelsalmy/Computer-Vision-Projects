"""Evaluate a trained detector and write metrics plus figures.

Produces, under ``--out``:

``metrics.json``                    every number reported in the README
``confusion_matrix_frames.png``     frame-level confusion matrix, in-domain
``confusion_matrix_videos.png``     video-level confusion matrix, in-domain
``roc_curves.png``                  ROC for the in-domain and transfer sets
``training_curve.png``              loss and validation AUC per epoch
``example_detections.png``          frames with the detected face box and crop
``manipulation_examples.png``       real versus manipulated face crops
``gradcam_examples.png``            Grad-CAM overlays for real and manipulated crops
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import face_detect, gradcam, model as model_lib, predict
from .aggregate import aggregate_video

SETS = (
    ("test_swap_alpha", "in-domain (swap_alpha)"),
    ("test_swap_seamless", "cross-generator (swap_seamless)"),
    ("test_recompress", "cross-tampering (recompress)"),
    ("test_control", "control (all unmanipulated)"),
)


def frame_metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    predictions = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else float("nan")
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "auc": auc,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def video_metrics(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    usable = [r for r in records if r["label"] is not None]
    y = np.asarray([r["true_label"] for r in usable])
    pred = np.asarray([r["label"] for r in usable])
    score = np.asarray([r["score"] for r in usable])
    majority = np.asarray([r["majority_label"] for r in usable])
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "n_videos": int(len(records)),
        "n_scored": int(len(usable)),
        "n_no_faces": int(len(records) - len(usable)),
        "accuracy": float(accuracy_score(y, pred)) if len(usable) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)) if len(usable) else float("nan"),
        "recall": float(recall_score(y, pred, zero_division=0)) if len(usable) else float("nan"),
        "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "majority_accuracy": float((majority == y).mean()) if len(usable) else float("nan"),
        "mean_agreement": float(np.mean([r["agreement"] for r in usable])) if len(usable) else float("nan"),
        "inconclusive": int(sum(1 for r in usable if r["majority_label"] is None)),
    }
    return result


def plot_confusion(matrix: List[List[int]], path: str, title: str) -> None:
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(4.2, 3.6), dpi=140)
    image = axis.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        axis.text(col, row, str(value), ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "black", fontsize=12)
    axis.set_xticks([0, 1]); axis.set_yticks([0, 1])
    axis.set_xticklabels(["real", "manipulated"]); axis.set_yticklabels(["real", "manipulated"])
    axis.set_xlabel("predicted"); axis.set_ylabel("actual"); axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout(); figure.savefig(path); plt.close(figure)


def plot_roc(curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]], path: str) -> None:
    figure, axis = plt.subplots(figsize=(5.0, 4.2), dpi=140)
    for label, (y, probs, auc) in curves.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, probs)
        axis.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axis.set_xlabel("false positive rate"); axis.set_ylabel("true positive rate")
    axis.set_title("Frame-level ROC"); axis.legend(loc="lower right", fontsize=7)
    figure.tight_layout(); figure.savefig(path); plt.close(figure)


def plot_training(history: Sequence[Dict[str, float]], path: str) -> None:
    epochs = [h["epoch"] for h in history]
    figure, axis = plt.subplots(figsize=(5.4, 3.6), dpi=140)
    axis.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train loss")
    axis.plot(epochs, [h["val_loss"] for h in history], marker="o", label="val loss")
    axis.set_xlabel("epoch"); axis.set_ylabel("cross-entropy loss")
    axis2 = axis.twinx()
    axis2.plot(epochs, [h["val_auc"] for h in history], marker="s", color="tab:green", label="val AUC")
    axis2.set_ylabel("validation AUC")
    lines = axis.get_lines() + axis2.get_lines()
    axis.legend(lines, [line.get_label() for line in lines], loc="center right", fontsize=7)
    axis.set_title("Training history")
    figure.tight_layout(); figure.savefig(path); plt.close(figure)


def figure_examples(data_dir: str, out_path: str, net, input_size: int, detector) -> int:
    """Write a strip of video frames with the detected face box and the crop used."""
    video_dir = os.path.join(data_dir, "videos")
    names = sorted(os.listdir(video_dir))[:6]
    tiles = []
    for name in names:
        for _, frame in face_detect.iter_frames(os.path.join(video_dir, name), max_frames=1):
            boxes = detector.detect(frame)
            annotated = frame.copy()
            if boxes:
                x, y, w, h = boxes[0]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                crop = face_detect.crop_face(frame, boxes[0], size=96)
                crop = cv2.resize(crop, (96, 96))
                annotated[0:96, 0:96] = crop
            cv2.putText(annotated, name.split("_label")[0], (8, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(annotated)
    if not tiles:
        return 0
    grid = np.hstack(tiles)
    cv2.imwrite(out_path, grid)
    return len(tiles)


def figure_manipulations(data_dir: str, out_path: str) -> None:
    figure, axes = plt.subplots(4, 4, figsize=(6.4, 6.4), dpi=140)
    panels = [
        ("test_swap_alpha", "swap_alpha (trained on)"),
        ("test_swap_seamless", "swap_seamless (held out)"),
        ("test_recompress", "recompress (held out)"),
        ("test_control", "control (unmanipulated)"),
    ]
    for row, (key, title) in enumerate(panels):
        data = np.load(os.path.join(data_dir, f"stills_{key}.npz"), allow_pickle=False)
        x, y, strength = data["X"], data["y"], data["strength"]
        reals = np.where(y == 0)[0][:2]
        fakes = np.where(y == 1)[0][:2]
        for col, index in enumerate(list(reals) + list(fakes)):
            axes[row, col].imshow(cv2.cvtColor(x[index], cv2.COLOR_BGR2RGB))
            kind = "real" if y[index] == 0 else f"manipulated s={strength[index]:.2f}"
            axes[row, col].set_title(kind, fontsize=7)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(title, fontsize=7)
        axes[row, 0].text(-0.1, 0.5, title, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="right", fontsize=7)
    figure.suptitle("Generated samples: real versus manipulated face crops", fontsize=8)
    figure.tight_layout(); figure.savefig(out_path); plt.close(figure)


def figure_gradcam(data_dir: str, out_path: str, net, input_size: int) -> None:
    data = np.load(os.path.join(data_dir, "stills_test_swap_alpha.npz"), allow_pickle=False)
    x, y = data["X"], data["y"]
    cam = gradcam.GradCAM(net)
    figure, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), dpi=140)
    for row, label in enumerate((0, 1)):
        indices = np.where(y == label)[0][:2]
        for col, index in enumerate(indices):
            crop = cv2.resize(x[index], (input_size, input_size), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            tensor = (tensor - 0.5) / 0.5
            heat, score = cam.generate(tensor, class_index=1)
            axes[row, 2 * col].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axes[row, 2 * col].set_title(f"{'real' if label == 0 else 'manipulated'} p={score:.2f}", fontsize=7)
            axes[row, 2 * col].axis("off")
            axes[row, 2 * col + 1].imshow(cv2.cvtColor(gradcam.overlay_cam(crop, heat), cv2.COLOR_BGR2RGB))
            axes[row, 2 * col + 1].set_title("Grad-CAM", fontsize=7)
            axes[row, 2 * col + 1].axis("off")
    figure.suptitle("Grad-CAM on the last convolutional block", fontsize=8)
    figure.tight_layout(); figure.savefig(out_path); plt.close(figure)


def evaluate_videos(data_dir: str, net, detector, input_size: int, threshold: float, stride: int = 2) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    with open(os.path.join(data_dir, "videos.csv"), "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for family in ("swap_alpha", "swap_seamless", "recompress"):
        records = []
        for row in rows:
            if row["family"] not in (family, "real"):
                continue
            path = os.path.join(data_dir, "videos", row["file"])
            decision = predict.predict_video(
                path, net, detector, input_size=input_size, threshold=threshold,
                method="mean", stride=stride
            )
            majority = aggregate_video(decision["frame_scores"], threshold=threshold, method="majority")
            records.append({
                "file": row["file"],
                "true_label": int(row["label"]),
                "label": decision["label"],
                "score": decision["score"],
                "majority_label": majority["label"],
                "agreement": decision["agreement"],
                "frames_with_faces": decision["frames_with_faces"],
            })
        results[family] = video_metrics(records)
        results[family]["records"] = records
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/generated")
    parser.add_argument("--checkpoint", default="models/face_classifier.pt")
    parser.add_argument("--out", default="docs/results")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--video-stride", type=int, default=2,
                        help="Detect on every Nth frame of each evaluation video")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    net, config, meta = model_lib.load_checkpoint(args.checkpoint)
    input_size = int(config.get("input_size", 64))
    detector = face_detect.HaarFaceDetector()

    metrics: Dict[str, object] = {
        "checkpoint": os.path.basename(args.checkpoint),
        "input_size": input_size,
        "threshold": args.threshold,
        "model_parameters": int(sum(p.numel() for p in net.parameters())),
        "training": {k: meta.get(k) for k in (
            "train_size", "val_size", "epochs_run", "batch_size", "learning_rate",
            "seed", "training_seconds", "best_val_auc", "torch_version")},
        "frames": {},
        "videos": {},
        "per_strength": {},
    }
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for key, label in SETS:
        path = os.path.join(args.data, f"stills_{key}.npz")
        if not os.path.exists(path):
            continue
        data = np.load(path, allow_pickle=False)
        x, y, strength = data["X"], data["y"], data["strength"]
        probs = np.asarray(predict.score_crops(list(x), net, input_size))
        result = frame_metrics(y, probs, args.threshold)
        result["label"] = label
        metrics["frames"][key] = result
        curves[label] = (y, probs, result["auc"])
        if key == "test_swap_alpha":
            plot_confusion(result["confusion_matrix"], os.path.join(args.out, "confusion_matrix_frames.png"),
                           "Frame-level, in-domain")
            breakdown = {}
            for value in sorted(np.unique(strength)):
                if value == 0:
                    continue
                mask = (strength == value)
                if mask.sum() == 0:
                    continue
                sub = frame_metrics(y[mask], probs[mask], args.threshold)
                breakdown[f"{value:.2f}"] = {
                    "n": sub["n"], "accuracy": sub["accuracy"], "auc": sub["auc"],
                    "recall": sub["recall"], "precision": sub["precision"],
                }
            metrics["per_strength"]["swap_alpha"] = breakdown

    if not args.skip_figures:
        plot_roc(curves, os.path.join(args.out, "roc_curves.png"))
        history = meta.get("history") or []
        if history:
            plot_training(history, os.path.join(args.out, "training_curve.png"))

    if not args.skip_figures:
        figure_manipulations(args.data, os.path.join(args.out, "manipulation_examples.png"))
        figure_gradcam(args.data, os.path.join(args.out, "gradcam_examples.png"), net, input_size)
        n_tiles = figure_examples(args.data, os.path.join(args.out, "example_detections.png"), net, input_size, detector)
        metrics["example_detections"] = n_tiles

    if not args.skip_videos:
        metrics["video_stride"] = args.video_stride
        video_results = evaluate_videos(
            args.data, net, detector, input_size, args.threshold, stride=args.video_stride
        )
        metrics["videos"] = video_results
        plot_confusion(
            video_results["swap_alpha"]["confusion_matrix"],
            os.path.join(args.out, "confusion_matrix_videos.png"),
            "Video-level, in-domain",
        )

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in metrics["frames"].items()}
    print(json.dumps(summary, indent=2))
    if metrics["videos"]:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "records"}
                          for k, v in metrics["videos"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
