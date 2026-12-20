"""Evaluate density models and the edge-density baseline on the same images.

Every estimator is scored on the same held-out images with the same metrics:
mean absolute error and root mean squared error of the count, Pearson
correlation between predicted and true counts, mean bias, and the same metrics
again inside low, medium and high ground-truth density bands.

Two reference points are always included, because a count model has to beat them
to be worth anything:

* the edge-density baseline, a texture score mapped to a count by a
  least-squares fit on the training split;
* a constant prediction equal to the mean training count, which uses no image
  information at all.

Several checkpoints can be scored in one run, so the pretrained model and the
from-scratch model are compared on identical images:

    python src/evaluate.py --data-root data/input --part part_A \
        --checkpoint scratch=docs/results/densitynet_part_A.pt \
        --checkpoint mobilenet=docs/results/densitynet_mobilenet_part_A.pt \
        --out docs/results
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

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b")


def parse_checkpoint(value: str) -> tuple[str, str]:
    """``LABEL=PATH`` or a bare path, labelled by its file name."""
    if "=" in value:
        label, path = value.split("=", 1)
        return label.strip(), path.strip()
    return Path(value).stem, value


def evaluate_split(estimators, samples, max_tile: int) -> tuple[list[dict], dict]:
    """Score every estimator on every image; returns per-image rows and timings."""
    rows = []
    seconds = {label: 0.0 for label, _, _ in estimators}
    for sample in samples:
        image_rgb = load_image_rgb(sample.image_path)
        row = {
            "image": sample.name,
            "true_count": float(load_points(sample.gt_path).shape[0]),
        }
        for label, model, stride in estimators:
            started = time.time()
            density = predict_density_map(
                model, image_rgb, stride=stride, max_tile=max_tile
            )
            elapsed = time.time() - started
            seconds[label] += elapsed
            row[f"pred_{label}"] = float(density.sum())
            row[f"seconds_{label}"] = elapsed
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        row["baseline_score"] = edge_density_score(bgr)
        rows.append(row)
    return rows, seconds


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


def plot_scatter(series, out_path: Path, title_suffix: str) -> None:
    """Predicted against true count, one panel per estimator plus the baseline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = list(series.items())
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.4 * columns, 4.3 * rows), sharex=True, sharey=True,
        squeeze=False,
    )
    all_true = np.concatenate([np.asarray(values[1]) for _, values in panels])
    all_pred = np.concatenate([np.asarray(values[0]) for _, values in panels])
    limit = max(all_true.max(), all_pred.max()) * 1.05
    for index, (axis, (label, (pred, true, _metrics))) in enumerate(
        zip(axes.ravel(), panels)
    ):
        axis.scatter(true, pred, s=14, alpha=0.65, edgecolors="none",
                     color=PALETTE[index % len(PALETTE)])
        axis.plot([0, limit], [0, limit], "--", color="grey", linewidth=1,
                  label="predicted = true")
        axis.set_title(f"{label}\nMAE {_metrics['mae']:.1f}, r {_metrics['pearson_r']:.2f}",
                       fontsize=9)
        axis.set_xlabel("ground-truth count")
        axis.set_ylabel("predicted count")
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        axis.grid(alpha=0.3)
        axis.legend(loc="upper left", fontsize=8)
    for axis in axes.ravel()[len(panels):]:
        axis.axis("off")
    figure.suptitle(f"Predicted vs true count, {title_suffix}")
    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def plot_bands(band_series, out_path: Path) -> None:
    """MAE per ground-truth density band, one bar per estimator."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [band["band"] for band in next(iter(band_series.values()))]
    counts = [band["n"] for band in next(iter(band_series.values()))]
    positions = np.arange(len(labels))
    width = 0.8 / max(1, len(band_series))
    figure, axis = plt.subplots(figsize=(8.2, 4.4))
    for index, (label, bands) in enumerate(band_series.items()):
        offset = (index - (len(band_series) - 1) / 2) * width
        axis.bar(positions + offset, [b["mae"] for b in bands], width,
                 label=label, color=PALETTE[index % len(PALETTE)])
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{label}\nn={n}" for label, n in zip(labels, counts)])
    axis.set_ylabel("mean absolute error (people)")
    axis.set_title("Count error by ground-truth density band")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def plot_examples(model, samples, out_path_dir: Path, stride: int, sigma: float,
                  count: int = 4, prefix: str = "", max_tile: int = 512) -> list[Path]:
    """Input, predicted density and ground-truth density for a spread of images."""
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
        density = predict_density_map(model, image_rgb, stride=stride, max_tile=max_tile)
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
        target_path = out_path_dir / f"example_{prefix}{sample.name}.png"
        figure.savefig(target_path, dpi=130)
        plt.close(figure)
        written.append(target_path)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/input")
    parser.add_argument("--part", default="part_A", choices=["part_A", "part_B"])
    parser.add_argument("--split", default="test_data")
    parser.add_argument("--checkpoint", action="append", default=None,
                        help="LABEL=PATH or PATH; repeat to compare several models")
    parser.add_argument("--out", default="docs/results")
    parser.add_argument("--tag", default=None, help="file-name tag, defaults to <part>_<split>")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA,
                        help="sigma for the ground-truth overlay only")
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--max-tile", type=int, default=512,
                        help="longest side processed in one forward pass")
    parser.add_argument("--extra-part", default=None,
                        help="optional second part to score with the same models")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.part}_{args.split}"

    requested = args.checkpoint or ["models/densitynet_part_A.pt"]
    estimators = []
    for value in requested:
        label, path = parse_checkpoint(value)
        model, config = load_model(path)
        stride = int(config.get("stride", 4))
        estimators.append((label, model, stride, path, config))
        print(
            f"loaded {path} as {label!r} "
            f"(arch={config.get('arch', 'scratch')}, stride={stride}, "
            f"trained {config.get('steps_completed')} steps on {config.get('part')})"
        )

    train_samples = list_split(args.data_root, args.part, "train_data")
    test_samples = list_split(args.data_root, args.part, args.split)
    print(f"test split {args.part}/{args.split}: {len(test_samples)} images")

    rows, seconds = evaluate_split(
        [(label, model, stride) for label, model, stride, _, _ in estimators],
        test_samples,
        args.max_tile,
    )

    train_counts = [float(load_points(s.gt_path).shape[0]) for s in train_samples]
    calibration = fit_count_calibration(
        [r["baseline_score"] for r in baseline_rows(train_samples)], train_counts
    )
    constant_count = float(np.mean(train_counts))
    baseline_counts = apply_count_calibration(
        [r["baseline_score"] for r in rows], calibration
    )

    truth = [r["true_count"] for r in rows]
    estimator_metrics = []
    scatter_series = {}
    band_series = {}
    for label, _model, stride, path, config in estimators:
        predicted = [r[f"pred_{label}"] for r in rows]
        overall = count_metrics(predicted, truth)
        bands = band_metrics(predicted, truth, DEFAULT_BANDS)
        estimator_metrics.append(
            {
                "label": label,
                "checkpoint": path,
                "stride": stride,
                "arch": config.get("arch", "scratch"),
                "parameters": config.get("parameters"),
                "trainable_parameters": config.get("trainable_parameters"),
                "train_seconds": config.get("train_seconds"),
                "train_config": config,
                "inference_seconds_total": round(seconds[label], 1),
                "inference_seconds_per_image": round(seconds[label] / len(rows), 3),
                "overall": overall,
                "bands": bands,
            }
        )
        scatter_series[label] = (predicted, truth, overall)
        band_series[label] = bands
        for row in rows:
            row[f"error_{label}"] = row[f"pred_{label}"] - row["true_count"]

    baseline_overall = count_metrics(baseline_counts, truth)
    constant_counts = np.full(len(truth), constant_count)
    constant_overall = count_metrics(constant_counts, truth)
    baseline_band_values = band_metrics(baseline_counts, truth, DEFAULT_BANDS)
    constant_band_values = band_metrics(constant_counts, truth, DEFAULT_BANDS)
    scatter_series["edge baseline (calibrated)"] = (baseline_counts, truth, baseline_overall)
    scatter_series["constant (train mean)"] = (constant_counts, truth, constant_overall)
    band_series["edge baseline"] = baseline_band_values
    band_series["constant"] = constant_band_values

    for row, base in zip(rows, baseline_counts):
        row["baseline_count"] = float(base)

    csv_path = out_dir / f"predictions_{tag}.csv"
    fieldnames = ["image", "true_count"]
    for label, *_ in estimators:
        fieldnames += [f"pred_{label}", f"error_{label}", f"seconds_{label}"]
    fieldnames += ["baseline_score", "baseline_count"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    metrics = {
        "split": f"{args.part}/{args.split}",
        "n_images": len(rows),
        "max_tile": args.max_tile,
        "estimators": estimator_metrics,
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

    if args.extra_part:
        extra_samples = list_split(args.data_root, args.extra_part, args.split)
        extra_rows, extra_seconds = evaluate_split(
            [(label, model, stride) for label, model, stride, _, _ in estimators],
            extra_samples,
            args.max_tile,
        )
        extra_truth = [r["true_count"] for r in extra_rows]
        metrics["cross_part"] = {
            "split": f"{args.extra_part}/{args.split}",
            "n_images": len(extra_rows),
            "estimators": [
                {
                    "label": label,
                    "overall": count_metrics(
                        [r[f"pred_{label}"] for r in extra_rows], extra_truth
                    ),
                    "bands": band_metrics(
                        [r[f"pred_{label}"] for r in extra_rows], extra_truth,
                        DEFAULT_BANDS,
                    ),
                    "inference_seconds_total": round(extra_seconds[label], 1),
                }
                for label, *_ in estimators
            ],
        }

    metrics_path = out_dir / f"metrics_{tag}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Figures last: the numbers above are already on disk if a plot fails.
    plot_scatter(scatter_series, out_dir / f"scatter_pred_vs_true_{tag}.png",
                 f"{args.part}/{args.split} (n={len(rows)})")
    plot_bands(band_series, out_dir / f"error_by_density_band_{tag}.png")
    examples = []
    for label, model, stride, _path, _config in estimators:
        examples += plot_examples(
            model, test_samples, out_dir / "examples", stride, args.sigma,
            count=args.examples, prefix=f"{label}_", max_tile=args.max_tile,
        )

    print(json.dumps(
        {m["label"]: m["overall"] for m in estimator_metrics}
        | {"baseline": baseline_overall, "constant_reference": constant_overall},
        indent=2,
    ))
    print(f"wrote {csv_path}")
    print(f"wrote {metrics_path}")
    for path in examples:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
