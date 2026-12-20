"""Evaluate the trained classifier on the held-out test split.

Everything reported here is measured, never assumed:

* the decision threshold is chosen on the validation split only (Youden's J);
* the test split is touched once, with that threshold fixed;
* metrics at the default 0.5 threshold are reported next to it, because the
  gap between the two is itself a finding about this model.

Outputs, written to `--out-dir` (default `docs/results`):
    metrics.json, confusion_matrix.png, reliability_diagram.png,
    roc_curve.png, prediction_examples.png
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import ChestXrayDataset, make_loader  # noqa: E402
from metrics import (  # noqa: E402
    binary_metrics,
    confusion_counts,
    expected_calibration_error,
    reliability_bins,
    select_threshold,
    threshold_for_sensitivity,
)
from model import load_model  # noqa: E402
from splits import load_split  # noqa: E402
from train import predict  # noqa: E402

N_BINS = 15


def infer(model, data_root: str, records, image_size: int, batch_size: int):
    dataset = ChestXrayDataset(data_root, records, image_size=image_size, train=False)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False)
    labels, probs, valid = predict(model, loader)
    paths = [dataset.path_of(index) for index in range(len(dataset))]
    return {"labels": labels, "probs": probs, "valid": valid, "paths": paths}


def _clean(labels, probs, valid):
    kept_labels = [label for label, ok in zip(labels, valid) if ok]
    kept_probs = [prob for prob, ok in zip(probs, valid) if ok]
    return kept_labels, kept_probs


def plot_confusion(metrics: Dict[str, Optional[float]], threshold: float, path: str, class_names: List[str]) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(matrix, cmap="Blues")
    for (row, column), value in np.ndenumerate(matrix):
        colour = "white" if value > matrix.max() * 0.6 else "black"
        ax.text(column, row, f"{int(value)}", ha="center", va="center", color=colour, fontsize=14)
    ax.set_xticks([0, 1], labels=class_names)
    ax.set_yticks([0, 1], labels=class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Test set, threshold = {threshold:.3f}\n(n = {int(matrix.sum())})", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(y_true, y_prob, ece: float, path: str, n_bins: int = N_BINS) -> None:
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    confidences = [entry["mean_confidence"] for entry in bins if entry["count"]]
    frequencies = [entry["fraction_positive"] for entry in bins if entry["count"]]
    counts = [entry["count"] for entry in bins if entry["count"]]
    fig, (ax, ax_count) = plt.subplots(
        2, 1, figsize=(5.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect calibration")
    ax.plot(confidences, frequencies, marker="o", color="#1f4e79", label="model")
    # Counts go in the histogram below; only the populated bins are labelled here.
    for confidence, frequency, count in zip(confidences, frequencies, counts):
        if count < 20:
            continue
        ax.annotate(f"n={count}", (confidence, frequency), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7, color="#555555", clip_on=False)
    ax.set_ylabel("Observed fraction positive")
    ax.set_title(f"Reliability diagram, test set\nECE = {ece:.3f} ({n_bins} equal-width bins)", fontsize=10)
    ax.set_ylim(-0.04, 1.10)
    ax.set_xlim(-0.04, 1.04)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    ax_count.bar(confidences, counts, width=0.05, color="#8faadc")
    for confidence, count in zip(confidences, counts):
        if count >= 20:
            ax_count.annotate(f"{count}", (confidence, count), textcoords="offset points",
                              xytext=(0, 3), ha="center", fontsize=6.5, color="#333333")
    ax_count.set_ylabel("Images")
    ax_count.set_xlabel("Predicted probability of PNEUMONIA (bin mean)")
    ax_count.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_prob, auc: float, path: str, operating_point: Dict[str, float]) -> None:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot(fpr, tpr, color="#1f4e79", linewidth=1.6, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.scatter(
        [1 - operating_point["specificity"]],
        [operating_point["sensitivity"]],
        color="#c00000",
        zorder=5,
        label=f"validation-selected threshold = {operating_point['threshold']:.3f}",
    )
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curve, test set", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(records, labels, probs, valid, threshold: float, path: str, class_names: List[str], count: int = 16) -> None:
    """Grid of test images ordered by interest: false negatives first, then false positives."""
    entries = []
    for position, (label, prob, ok) in enumerate(zip(labels, probs, valid)):
        if not ok:
            continue
        predicted = 1 if prob >= threshold else 0
        if label == 1 and predicted == 0:
            category, rank = "false negative", 0
        elif label == 0 and predicted == 1:
            category, rank = "false positive", 1
        elif label == 1:
            category, rank = "true positive", 2
        else:
            category, rank = "true negative", 3
        entries.append((rank, abs(prob - threshold), position, category, label, prob))
    entries.sort(key=lambda item: (item[0], item[1]))
    chosen = entries[:count]

    columns = 4
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 3.0))
    axes = np.atleast_2d(axes)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (_, _, position, category, label, prob) in zip(axes.ravel(), chosen):
        with Image.open(records[position]) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(
            f"{category}\ntrue: {class_names[label]}  p(PNEUMONIA)={prob:.3f}",
            fontsize=7.5,
            color="#c00000" if category.startswith("false") else "#222222",
        )
    fig.suptitle(f"Example test predictions at threshold {threshold:.3f} (false negatives first)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the trained model on the test split.")
    parser.add_argument("--splits", default="data/output/splits.json")
    parser.add_argument("--model", default="data/output/run/model.pt")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-dir", default="docs/results")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-bins", type=int, default=N_BINS)
    parser.add_argument("--sensitivity-target", type=float, default=0.90)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    split_data = load_split(args.splits)
    data_root = args.data_root or split_data["data_root"]
    model, meta = load_model(args.model)
    image_size = int(meta.get("image_size", 160))
    class_names = list(meta.get("class_names", ["NORMAL", "PNEUMONIA"]))

    started = time.time()
    val = infer(model, data_root, split_data["splits"]["val"], image_size, args.batch_size)
    test = infer(model, data_root, split_data["splits"]["test"], image_size, args.batch_size)
    inference_seconds = time.time() - started

    val_labels, val_probs = _clean(val["labels"], val["probs"], val["valid"])
    test_labels, test_probs = _clean(test["labels"], test["probs"], test["valid"])

    chosen = select_threshold(val_labels, val_probs)
    sensitivity_threshold = threshold_for_sensitivity(val_labels, val_probs, args.sensitivity_target)

    test_metrics = binary_metrics(test_labels, test_probs, chosen["threshold"])
    test_at_half = binary_metrics(test_labels, test_probs, 0.5)
    val_metrics = binary_metrics(val_labels, val_probs, chosen["threshold"])
    ece = expected_calibration_error(test_labels, test_probs, n_bins=args.n_bins)
    val_ece = expected_calibration_error(val_labels, val_probs, n_bins=args.n_bins)
    brier = float(np.mean((np.array(test_probs) - np.array(test_labels)) ** 2))

    sensitivity_point = None
    if sensitivity_threshold is not None:
        sensitivity_point = {
            "threshold": sensitivity_threshold,
            "test": binary_metrics(test_labels, test_probs, sensitivity_threshold),
        }

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {
            "name": "Chest X-Ray Images (Pneumonia)",
            "data_root": data_root,
            "split_summary": split_data.get("summary"),
            "split_seed": split_data.get("seed"),
            "split_ratios": split_data.get("ratios"),
        },
        "model": {
            "arch": meta.get("arch", "resnet18"),
            "image_size": image_size,
            "epochs": meta.get("epochs"),
            "batch_size": meta.get("batch_size"),
            "lr": meta.get("lr"),
            "weight_decay": meta.get("weight_decay"),
            "class_weights": meta.get("class_weights"),
            "training_seconds": meta.get("training_seconds"),
            "history": meta.get("history"),
        },
        "threshold_selection": {
            "criterion": "Youden's J on the validation split",
            "validation": chosen,
        },
        "validation_metrics_at_chosen_threshold": val_metrics,
        "test_metrics_at_chosen_threshold": test_metrics,
        "test_metrics_at_0_5": test_at_half,
        "test_calibration": {
            "expected_calibration_error": ece,
            "n_bins": args.n_bins,
            "brier_score": brier,
            "validation_expected_calibration_error": val_ece,
        },
        "sensitivity_operating_point": sensitivity_point,
        "skipped_unreadable": {"val": len(val["labels"]) - len(val_labels), "test": len(test["labels"]) - len(test_labels)},
        "inference_seconds": inference_seconds,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    if not args.no_figures:
        plot_confusion(test_metrics, chosen["threshold"], os.path.join(args.out_dir, "confusion_matrix.png"), class_names)
        plot_reliability(test_labels, test_probs, ece, os.path.join(args.out_dir, "reliability_diagram.png"), n_bins=args.n_bins)
        plot_roc(test_labels, test_probs, test_metrics["roc_auc"], os.path.join(args.out_dir, "roc_curve.png"), chosen)
        plot_examples(
            [os.path.join(data_root, record["path"]) for record in split_data["splits"]["test"]],
            test["labels"],
            test["probs"],
            test["valid"],
            chosen["threshold"],
            os.path.join(args.out_dir, "prediction_examples.png"),
            class_names,
        )

    print(json.dumps({key: report[key] for key in (
        "threshold_selection", "test_metrics_at_chosen_threshold", "test_metrics_at_0_5", "test_calibration"
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
