"""Evaluate a trained checkpoint on the held-out AHCD test split.

Writes to ``docs/results/``:
  * ``metrics.json``             overall accuracy, macro F1, counts, run metadata
  * ``per_class_metrics.csv``    precision / recall / F1 / support per class
  * ``most_confused_pairs.csv``  the largest off-diagonal confusion cells
  * ``confusion_matrix.png``     28x28 row-normalised confusion matrix
  * ``sample_predictions.png``   correct and incorrect examples
  * ``synthetic_line_eval.json`` end-to-end result on rendered isolated-character lines

The test split is used here and nowhere else: ``src/train.py`` never reads it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader  # noqa: E402

from .dataset import AhcdDataset, class_mapping, discover, split_dir  # noqa: E402
from .model import load_model  # noqa: E402
from .pipeline import classify_image_array  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the AHCD character classifier")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "ahcd"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models" / "arabic_char_cnn.pt"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "docs" / "results"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--synthetic-lines", type=int, default=60,
                        help="number of rendered isolated-character lines for the pipeline check")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def collect_predictions(model, device, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []
    all_conf: List[float] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            all_true.extend(targets.tolist())
            all_pred.extend(pred.tolist())
            all_conf.extend(conf.tolist())
    return np.array(all_true), np.array(all_pred), np.array(all_conf)


def plot_confusion(cm: np.ndarray, classes: List[dict], path: Path) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([c["label"] for c in classes], fontsize=7)
    ax.set_yticklabels([f"{c['label']} {c['char']}" for c in classes], fontsize=7)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("AHCD test split: row-normalised confusion matrix")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_samples(images: np.ndarray, truths: np.ndarray, preds: np.ndarray, confs: np.ndarray,
                 classes: List[dict], path: Path, per_group: int = 12, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    correct_idx = np.flatnonzero(truths == preds)
    wrong_idx = np.flatnonzero(truths != preds)
    chosen = list(rng.choice(correct_idx, size=min(per_group, len(correct_idx)), replace=False))
    if len(wrong_idx):
        chosen += list(rng.choice(wrong_idx, size=min(per_group, len(wrong_idx)), replace=False))

    cols = 6
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, chosen):
        ok = truths[idx] == preds[idx]
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=1)
        true_entry = classes[int(truths[idx])]
        pred_entry = classes[int(preds[idx])]
        colour = "green" if ok else "crimson"
        ax.set_title(
            f"true {true_entry['label']} {true_entry['name']} -> "
            f"pred {pred_entry['label']} {pred_entry['name']}\nconf {confs[idx]:.2f}",
            fontsize=6.5,
            color=colour,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(colour)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Test predictions (green: correct, red: incorrect)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_class_grid(images: np.ndarray, labels: np.ndarray, classes: List[dict], path: Path) -> None:
    """One example per class, labelled, as evidence for the class mapping."""
    fig, axes = plt.subplots(4, 7, figsize=(10, 6.5))
    axes = axes.ravel()
    for ax, entry in zip(axes, classes):
        idx = int(np.flatnonzero(labels == entry["index"])[0])
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{entry['label']}: {entry['name']}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(classes):]:
        ax.axis("off")
    fig.suptitle("AHCD class mapping: one training example per label", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_line(glyphs: List[np.ndarray], rng: np.random.Generator, gap: int = 6) -> tuple[np.ndarray, int]:
    """Place isolated glyphs on a shared baseline and return the canvas.

    Each glyph is cropped to its ink bounding box and pasted so that all ink
    centres share one baseline, which is how a line of separate characters would
    sit. Glyphs are pasted left to right; Arabic reading order is right to left,
    so the expected sequence is the reverse of the paste order.
    """
    crops = []
    for glyph in glyphs:
        binary = (glyph > 127).astype(np.uint8) * 255
        ys, xs = np.nonzero(binary)
        crops.append(binary[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    height = max(c.shape[0] for c in crops) + 12
    total = sum(c.shape[1] for c in crops) + gap * (len(crops) + 1)
    canvas = np.zeros((height, total), dtype=np.uint8)
    x = gap
    for crop in crops:
        h, w = crop.shape
        y = (height - h) // 2
        canvas[y : y + h, x : x + w] = np.maximum(canvas[y : y + h, x : x + w], crop)
        x += w + gap
    return canvas, gap


def synthetic_line_evaluation(model, classes, images: np.ndarray, labels: np.ndarray,
                              n_lines: int, seed: int) -> Dict[str, object]:
    """End-to-end check on rendered lines of isolated characters.

    This is not word OCR: the glyphs are the same isolated characters the model
    was trained on, pasted with gaps, so no cursive joining is involved. It
    measures the segmentation + classification path rather than the classifier
    alone.
    """
    rng = np.random.default_rng(seed)
    per_line = 5
    correct = 0
    total = 0
    unit_count_matches = 0
    failures: List[dict] = []
    for line_no in range(n_lines):
        indices = rng.choice(len(images), size=per_line, replace=False)
        glyphs = [(images[i] * 255).astype(np.uint8) for i in indices]
        expected = [classes[int(labels[i])]["char"] for i in indices]
        canvas, _ = render_line(glyphs, rng)
        result = classify_image_array(canvas, model, classes)
        predicted = [p["char"] for p in result["predictions"]]
        expected_rtl = list(reversed(expected))
        if len(predicted) == len(expected_rtl):
            unit_count_matches += 1
        line_correct = sum(1 for a, b in zip(predicted, expected_rtl) if a == b)
        correct += line_correct
        total += len(expected)
        if line_correct != len(expected) and len(failures) < 10:
            failures.append(
                {
                    "line": line_no,
                    "expected_rtl": "".join(expected_rtl),
                    "predicted": "".join(predicted),
                    "units_detected": result["units"],
                    "components": result["components"],
                }
            )
    return {
        "lines": n_lines,
        "characters_per_line": per_line,
        "characters_total": total,
        "character_accuracy": round(correct / max(total, 1), 6),
        "lines_with_matching_unit_count": unit_count_matches,
        "note": "rendered isolated characters, not cursive words; measures segmentation + classification",
        "example_failures": failures,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model, classes = load_model(args.checkpoint, device=args.device)
    device = torch.device(args.device)

    test_samples = discover(split_dir(args.data_root, "test"))
    test_ds = AhcdDataset(test_samples, augment=False)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    started = time.time()
    truths, preds, confs = collect_predictions(model, device, loader)
    elapsed = time.time() - started

    labels_present = list(range(len(classes)))
    accuracy = float(accuracy_score(truths, preds))
    macro_f1 = float(f1_score(truths, preds, average="macro", labels=labels_present, zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        truths, preds, labels=labels_present, zero_division=0
    )
    cm = confusion_matrix(truths, preds, labels=labels_present)

    per_class_rows = []
    for i, entry in enumerate(classes):
        per_class_rows.append(
            {
                "index": entry["index"],
                "label": entry["label"],
                "char": entry["char"],
                "name": entry["name"],
                "precision": round(float(precision[i]), 6),
                "recall": round(float(recall[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(support[i]),
            }
        )
    with (results_dir / "per_class_metrics.csv").open("w", encoding="utf-8") as handle:
        handle.write("index,label,char,name,precision,recall,f1,support\n")
        for row in per_class_rows:
            handle.write(
                f"{row['index']},{row['label']},{row['char']},{row['name']},"
                f"{row['precision']},{row['recall']},{row['f1']},{row['support']}\n"
            )

    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i == j or cm[i, j] == 0:
                continue
            pairs.append(
                {
                    "true_label": classes[i]["label"],
                    "true_char": classes[i]["char"],
                    "predicted_label": classes[j]["label"],
                    "predicted_char": classes[j]["char"],
                    "count": int(cm[i, j]),
                    "share_of_true_class": round(float(cm[i, j] / max(1, cm[i].sum())), 6),
                }
            )
    pairs.sort(key=lambda p: (-p["count"], p["true_label"], p["predicted_label"]))
    top_pairs = pairs[:10]
    with (results_dir / "most_confused_pairs.csv").open("w", encoding="utf-8") as handle:
        handle.write("true_label,true_char,predicted_label,predicted_char,count,share_of_true_class\n")
        for row in top_pairs:
            handle.write(
                f"{row['true_label']},{row['true_char']},{row['predicted_label']},"
                f"{row['predicted_char']},{row['count']},{row['share_of_true_class']}\n"
            )

    plot_confusion(cm, classes, results_dir / "confusion_matrix.png")
    plot_samples(test_ds.images.astype(np.float32) / 255.0, truths, preds, confs, classes,
                 results_dir / "sample_predictions.png", seed=args.seed)
    plot_class_grid(test_ds.images.astype(np.float32) / 255.0, test_ds.targets, classes,
                    results_dir / "class_samples.png")

    line_result = synthetic_line_evaluation(
        model, classes, test_ds.images.astype(np.float32) / 255.0, test_ds.targets,
        args.synthetic_lines, args.seed,
    )
    (results_dir / "synthetic_line_eval.json").write_text(
        json.dumps(line_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    metrics = {
        "dataset": "AHCD (Arabic Handwritten Characters Dataset), official test split",
        "checkpoint": str(Path(args.checkpoint).name),
        "test_samples": int(len(truths)),
        "classes": len(classes),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "mean_confidence": round(float(confs.mean()), 6),
        "evaluation_seconds": round(elapsed, 2),
        "per_class": per_class_rows,
        "most_confused_pairs": top_pairs,
        "synthetic_line_character_accuracy": line_result["character_accuracy"],
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"test samples: {len(truths)}")
    print(f"accuracy: {accuracy:.4f}")
    print(f"macro F1: {macro_f1:.4f}")
    print(f"evaluation time: {elapsed:.1f}s")
    print(f"synthetic line character accuracy: {line_result['character_accuracy']:.4f}")
    print("worst classes by recall:")
    worst = sorted(per_class_rows, key=lambda r: r["recall"])[:5]
    for row in worst:
        print(f"  label {row['label']:2d} {row['char']} recall={row['recall']:.3f} precision={row['precision']:.3f}")
    print(f"wrote results to {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
