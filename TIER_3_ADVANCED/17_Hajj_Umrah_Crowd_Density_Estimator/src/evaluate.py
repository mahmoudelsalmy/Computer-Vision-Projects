"""Evaluate the trained density model and the edge-density baseline.

Both estimators are scored on the same held-out images with the same metrics:
mean absolute error and root mean squared error of the count, Pearson
correlation between predicted and true counts, and the same three metrics again
inside low, medium and high ground-truth density bands.

The edge-density baseline produces a texture score, not a count. To put it on
the same scale its score is mapped to a count by a least-squares linear fit on
the training split, and that fitted map is applied unchanged to the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from baseline import (
    apply_count_calibration,
    edge_density_score,
    fit_count_calibration,
    overlay_density,
)
from dataset import list_split, load_image_rgb, load_points
from density import DEFAULT_SIGMA, points_to_density_map, upsample_density
from metrics import DEFAULT_BANDS, band_metrics, count_metrics
from model import load_model, predict_density_map


def evaluate_split(model, samples, stride: int) -> tuple[list[dict], float]:
    rows = []
    total_seconds = 0.0
    for sample in samples:
        image_rgb = load_image_rgb(sample.image_path)
        started = time.time()
        density = predict_density_map(model, image_rgb, stride=stride)
        elapsed = time.time() - started
        total_seconds += elapsed
        true_count = float(load_points(sample.gt_path).shape[0])
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        rows.append(
            {
                "image": sample.name,
                "true_count": true_count,
                "pred_count": float(density.sum()),
                "baseline_score": edge_density_score(bgr),
                "inference_seconds": elapsed,
            }
        )
    return rows, total_seconds


def baseline_rows(samples) -> list[dict]:
    rows = []
    for sample in samples:
        bgr = cv2.cvtColor(load_image_rgb(sample.image_path), cv2.COLOR_RGB2BGR)
        rows.append(
            {
                "image": sample.name,
                "true_count": float(load_points(sample.gt_path).shape[0]),
                "baseline_score": edge_density_score(bgr),
            }
        )
    return rows


def plot_scatter(rows, baseline_counts, out_path: Path, title_suffix: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true = np.array([r["true_count"] for r in rows])
    pred = np.array([r["pred_count"] for r in rows])
    base = np.asarray(baseline_counts, dtype=np.float64)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    panels = [
        (axes[0], pred, "Density-map model"),
        (axes[1], base, "Edge-density baseline (calibrated)"),
    ]
    for axis, values, label in panels:
        axis.scatter(true, values, s=14, alpha=0.65, edgecolors="none")
        limit = max(true.max(), values.max()) * 1.05
        axis.plot([0, limit], [0, limit], "--", color="grey", linewidth=1,
                  label="predicted = true")
        axis.set_title(label)
        axis.set_xlabel("ground-truth count")
        axis.set_ylabel("predicted count")
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        axis.grid(alpha=0.3)
        axis.legend(loc="upper left", fontsize=8)
    figure.suptitle(f"Predicted vs true count, {title_suffix}")
    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def plot_bands(model_bands, baseline_bands, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [band["band"] for band in model_bands]
    counts = [band["n"] for band in model_bands]
    positions = np.arange(len(labels))
    width = 0.38

    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    axis.bar(positions - width / 2, [b["mae"] for b in model_bands], width,
             label="density-map model")
    axis.bar(positions + width / 2, [b["mae"] for b in baseline_bands], width,
             label="edge-density baseline")
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{label}\nn={n}" for label, n in zip(labels, counts)])
    axis.set_ylabel("mean absolute error (people)")
    axis.set_title("Count error by ground-truth density band")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def plot_examples(model, samples, out_path_dir: Path, stride: int, sigma: float,
                  count: int = 4) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = np.array([load_points(s.gt_path).shape[0] for s in samples])
    order = np.argsort(counts)
    targets = np.percentile(counts, [5, 35, 65, 95])
    chosen = []
    for target in targets:
        index = int(order[np.argmin(np.abs(counts[order] - target))])
        if index not in chosen:
            chosen.append(index)
    chosen = chosen[:count]

    out_path_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for index in chosen:
        sample = samples[index]
        image_rgb = load_image_rgb(sample.image_path)
        height, width = image_rgb.shape[:2]
        density = predict_density_map(model, image_rgb, stride=stride)
        predicted = float(density.sum())
        points = load_points(sample.gt_path)
        truth_density = points_to_density_map(points, height, width, sigma=sigma)

        pred_vis = upsample_density(density, height, width)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        axes[0].imshow(image_rgb)
        axes[0].set_title(f"{sample.name}: input")
        axes[1].imshow(cv2.cvtColor(overlay_density(bgr, pred_vis, alpha=0.45),
                                    cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"predicted count {predicted:.0f} (true {points.shape[0]})")
        axes[2].imshow(cv2.cvtColor(overlay_density(bgr, truth_density, alpha=0.45),
                                    cv2.COLOR_BGR2RGB))
        axes[2].set_title(f"ground-truth density ({points.shape[0]} points)")
        for axis in axes:
            axis.axis("off")
        figure.tight_layout()
        target_path = out_path_dir / f"example_{sample.name}.png"
        figure.savefig(target_path, dpi=130)
        plt.close(figure)
        written.append(target_path)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/input")
    parser.add_argument("--part", default="part_A", choices=["part_A", "part_B"])
    parser.add_argument("--split", default="test_data")
    parser.add_argument("--checkpoint", default="models/densitynet_part_A.pt")
    parser.add_argument("--out", default="docs/results")
    parser.add_argument("--tag", default=None, help="file-name tag, defaults to <part>_<split>")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--extra-part", default=None,
                        help="optional second part to score with the same model")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.part}_{args.split}"

    model, config = load_model(args.checkpoint)
    stride = int(config.get("stride", 4))
    print(f"loaded {args.checkpoint} (width={config.get('width')}, "
          f"trained {config.get('steps_completed')} steps on {config.get('part')})")

    train_samples = list_split(args.data_root, args.part, "train_data")
    test_samples = list_split(args.data_root, args.part, args.split)
    print(f"test split {args.part}/{args.split}: {len(test_samples)} images")

    rows, inference_seconds = evaluate_split(model, test_samples, stride)
    train_counts = [float(load_points(s.gt_path).shape[0]) for s in train_samples]
    calibration = fit_count_calibration(
        [r["baseline_score"] for r in baseline_rows(train_samples)], train_counts
    )
    # Reference point: a constant prediction equal to the mean training count.
    # It shows how much of the baseline's apparent accuracy is just the prior.
    constant_count = float(np.mean(train_counts))
    baseline_counts = apply_count_calibration(
        [r["baseline_score"] for r in rows], calibration
    )

    predicted = [r["pred_count"] for r in rows]
    truth = [r["true_count"] for r in rows]
    model_overall = count_metrics(predicted, truth)
    baseline_overall = count_metrics(baseline_counts, truth)
    constant_counts = np.full(len(truth), constant_count)
    constant_overall = count_metrics(constant_counts, truth)
    model_bands = band_metrics(predicted, truth, DEFAULT_BANDS)
    baseline_band_values = band_metrics(baseline_counts, truth, DEFAULT_BANDS)
    constant_band_values = band_metrics(constant_counts, truth, DEFAULT_BANDS)

    for row, base in zip(rows, baseline_counts):
        row["baseline_count"] = float(base)
        row["error"] = row["pred_count"] - row["true_count"]

    csv_path = out_dir / f"predictions_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image", "true_count", "pred_count", "error",
                "baseline_score", "baseline_count", "inference_seconds",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    metrics = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_config": config,
        "split": f"{args.part}/{args.split}",
        "n_images": len(rows),
        "inference_seconds_total": round(inference_seconds, 1),
        "inference_seconds_per_image": round(inference_seconds / len(rows), 3),
        "model": {"overall": model_overall, "bands": model_bands},
        "baseline": {
            "calibration": calibration,
            "overall": baseline_overall,
            "bands": baseline_band_values,
        },
        "constant_reference": {
            "value": constant_count,
            "overall": constant_overall,
            "bands": constant_band_values,
        },
    }

    plot_scatter(rows, baseline_counts, out_dir / f"scatter_pred_vs_true_{tag}.png",
                 f"{args.part}/{args.split} (n={len(rows)})")
    plot_bands(model_bands, baseline_band_values,
               out_dir / f"error_by_density_band_{tag}.png")
    examples = plot_examples(
        model, test_samples, out_dir / "examples", stride, args.sigma, count=args.examples
    )

    if args.extra_part:
        extra_samples = list_split(args.data_root, args.extra_part, args.split)
        extra_rows, extra_seconds = evaluate_split(model, extra_samples, stride)
        metrics["cross_part"] = {
            "split": f"{args.extra_part}/{args.split}",
            "n_images": len(extra_rows),
            "overall": count_metrics(
                [r["pred_count"] for r in extra_rows],
                [r["true_count"] for r in extra_rows],
            ),
            "bands": band_metrics(
                [r["pred_count"] for r in extra_rows],
                [r["true_count"] for r in extra_rows],
                DEFAULT_BANDS,
            ),
            "inference_seconds_total": round(extra_seconds, 1),
        }

    metrics_path = out_dir / f"metrics_{tag}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps({
        "model": model_overall,
        "baseline": baseline_overall,
        "constant_reference": constant_overall,
    }, indent=2))
    print(f"wrote {csv_path}")
    print(f"wrote {metrics_path}")
    for path in examples:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
