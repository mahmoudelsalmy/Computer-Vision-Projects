"""Result figures: confusion matrix, training curves, model comparison."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGURE_DPI = 150


def _short(label: str) -> str:
    """Compact tick label: ``Tomato___Late_blight`` -> ``Tomato / Late blight``."""
    if "___" in label:
        crop, condition = label.split("___", 1)
        crop = crop.replace("_", " ")
        condition = condition.replace("_", " ").strip()
        return f"{crop} / {condition}"
    return label.replace("_", " ")


def confusion_figure(
    matrix: np.ndarray,
    labels: Sequence[str],
    path: str,
    title: str,
    normalise: bool = True,
) -> str:
    matrix = np.asarray(matrix, dtype=np.float64)
    if normalise:
        row = matrix.sum(axis=1, keepdims=True)
        shown = np.divide(matrix, np.where(row > 0, row, 1.0))
    else:
        shown = matrix

    size = max(8.0, 0.32 * len(labels) + 3.0)
    fig, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(shown, cmap="Blues", vmin=0.0, vmax=shown.max() if shown.max() > 0 else 1.0)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels([_short(l) for l in labels], rotation=90, fontsize=5)
    axis.set_yticklabels([_short(l) for l in labels], fontsize=5)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title, fontsize=9)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="row-normalised rate")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def training_curve_figure(history: Sequence[Dict[str, float]], path: str) -> str:
    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    left.plot(epochs, [row["train_loss"] for row in history], marker="o")
    left.set_xlabel("epoch")
    left.set_ylabel("training loss")
    left.set_title("Training loss")
    left.grid(alpha=0.3)

    right.plot(epochs, [row["val_accuracy"] for row in history], marker="o", label="validation accuracy")
    right.plot(epochs, [row["val_macro_f1"] for row in history], marker="s", label="validation macro F1")
    right.set_xlabel("epoch")
    right.set_ylabel("score")
    right.set_ylim(0.0, 1.02)
    right.set_title("Validation scores")
    right.grid(alpha=0.3)
    right.legend(fontsize=7)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def comparison_figure(results: Dict[str, Dict[str, float]], path: str) -> str:
    """Grouped bars of accuracy and macro F1 per model and condition."""
    conditions = sorted({row["condition"] for row in results.values()})
    models = sorted({row["model"] for row in results.values()})
    width = 0.8 / max(1, len(models))

    fig, axis = plt.subplots(figsize=(max(7.0, 2.0 * len(conditions) + 3.0), 4.0))
    positions = np.arange(len(conditions))
    for index, model in enumerate(models):
        values = [
            results.get(f"{model}|{condition}", {}).get("accuracy", 0.0) for condition in conditions
        ]
        axis.bar(positions + index * width, values, width=width, label=model)
    axis.set_xticks(positions + width * (len(models) - 1) / 2)
    axis.set_xticklabels(conditions, rotation=15)
    axis.set_ylabel("accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Accuracy by model and evaluation condition")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def region_figure(
    colour: np.ndarray,
    segmented: np.ndarray,
    background: np.ndarray,
    path: str,
    label: str,
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for axis, image, caption in zip(
        axes,
        (colour, segmented, background),
        ("original", "segmented (leaf mask)", "background region only"),
    ):
        axis.imshow(image)
        axis.set_title(caption, fontsize=8)
        axis.axis("off")
    fig.suptitle(_short(label), fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path
