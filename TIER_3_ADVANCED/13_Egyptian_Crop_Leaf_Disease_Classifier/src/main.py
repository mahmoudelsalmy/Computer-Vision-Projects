"""Experiment driver: features, classical baselines, CNN fine-tuning, evaluation.

Stages write their artefacts into ``--work`` and are skipped when their output
already exists, so a slow CPU run can be stopped and continued with the same
command. ``--force`` recomputes everything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import classical, cnn, figures, metrics, splits
from . import data as image_data
from . import stress


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_records(raw_dir: str) -> Tuple[List[Dict[str, str]], List[str], Dict[str, int]]:
    manifest_path = os.path.join(raw_dir, "split_manifest.csv")
    if not os.path.isfile(manifest_path):
        raise SystemExit(
            "PlantVillage is not present; fetch it first:\n"
            "  python -m src.fetch_data --out data/raw\n"
            f"missing: {manifest_path}"
        )
    records = splits.read_manifest(manifest_path)
    classes = sorted({row["class_name"] for row in records})
    class_to_index = {name: index for index, name in enumerate(classes)}
    return records, classes, class_to_index


def by_split(records: Sequence[Dict[str, str]], split: str) -> List[Dict[str, str]]:
    return [row for row in records if row["split"] == split]


def _subset_per_class(
    records: Sequence[Dict[str, str]], per_class: int, seed: int = 0
) -> List[Dict[str, str]]:
    """Deterministic cap of ``per_class`` rows per class, keeping class order."""
    if per_class <= 0:
        return list(records)
    counts: Dict[str, int] = {}
    chosen: List[Dict[str, str]] = []
    for row in sorted(records, key=lambda r: (r["class_name"], r["path"])):
        taken = counts.get(row["class_name"], 0)
        if taken >= per_class:
            continue
        counts[row["class_name"]] = taken + 1
        chosen.append(row)
    return chosen


def stage_features(args, records, classes, class_to_index) -> Dict[str, str]:
    """Cache descriptor matrices for the regions and variants the report needs."""
    work = args.work
    os.makedirs(work, exist_ok=True)
    images_root = os.path.join(args.raw, "images")
    paths: Dict[str, str] = {}

    jobs = [
        ("full_train", by_split(records, "train"), "full", "color"),
        ("full_val", by_split(records, "val"), "full", "color"),
        ("full_test", by_split(records, "test"), "full", "color"),
        (
            "leaf_probe_train",
            _subset_per_class(by_split(records, "train"), args.probe_train_per_class),
            "leaf",
            "color",
        ),
        ("leaf_probe_test", by_split(records, "test"), "leaf", "color"),
        (
            "background_probe_train",
            _subset_per_class(by_split(records, "train"), args.probe_train_per_class),
            "background",
            "color",
        ),
        ("background_probe_test", by_split(records, "test"), "background", "color"),
    ]

    for name, subset, region, variant in jobs:
        target = os.path.join(work, f"features_{name}.npz")
        paths[name] = target
        if os.path.isfile(target) and not args.force:
            _log(f"features {name}: cached")
            continue
        started = time.time()
        matrix, labels, kept, stats = classical.build_feature_matrix(
            subset, images_root, class_to_index, region=region, variant=variant
        )
        np.savez_compressed(
            target,
            X=matrix,
            y=labels,
            paths=np.array([row["path"] for row in kept]),
            class_names=np.array([row["class_name"] for row in kept]),
            stats=json.dumps(stats),
        )
        _log(
            f"features {name}: {matrix.shape[0]} x {matrix.shape[1]} in {time.time() - started:.1f}s "
            f"({stats})"
        )
    return paths


def _load_features(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return payload["X"], payload["y"]


def stage_classical(args, records, classes, class_to_index, feature_paths) -> Dict[str, object]:
    work = args.work
    results: Dict[str, object] = {}
    X_train, y_train = _load_features(feature_paths["full_train"])
    X_val, y_val = _load_features(feature_paths["full_val"])
    X_test, y_test = _load_features(feature_paths["full_test"])
    _log(f"classical: train {X_train.shape} val {X_val.shape} test {X_test.shape}")

    for name in classical.MODEL_NAMES:
        target = os.path.join(work, f"classical_{name}.npz")
        if os.path.isfile(target) and not args.force:
            with np.load(target, allow_pickle=False) as payload:
                val_pred = payload["val_pred"]
                test_pred = payload["test_pred"]
            _log(f"classical {name}: cached")
        else:
            started = time.time()
            model = classical.make_model(name, seed=args.seed)
            model.fit(X_train, y_train)
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)
            np.savez_compressed(target, val_pred=val_pred, test_pred=test_pred)
            _log(f"classical {name}: fitted in {time.time() - started:.1f}s")

        val_metrics = metrics.summarise(y_val, val_pred, classes)
        test_metrics = metrics.summarise(y_test, test_pred, classes)
        results[name] = {
            "val": val_metrics,
            "test": test_metrics,
            "train_seconds": None,
        }
        _log(
            f"classical {name}: val acc={val_metrics['accuracy']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} | test acc={test_metrics['accuracy']:.4f} "
            f"macro_f1={test_metrics['macro_f1']:.4f}"
        )
    return results


def stage_probes(args, records, classes, class_to_index, feature_paths) -> Dict[str, object]:
    """Region probes: how much class information sits in leaf pixels vs backdrop."""
    probes: Dict[str, object] = {}
    for region in ("leaf", "background"):
        X_train, y_train = _load_features(feature_paths[f"{region}_probe_train"])
        X_test, y_test = _load_features(feature_paths[f"{region}_probe_test"])
        model = classical.make_model("logreg", seed=args.seed)
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        scores = metrics.summarise(y_test, prediction, classes)
        probes[region] = scores
        _log(
            f"probe {region}: train={X_train.shape[0]} test={X_test.shape[0]} "
            f"acc={scores['accuracy']:.4f} macro_f1={scores['macro_f1']:.4f}"
        )
    probes["chance_accuracy"] = 1.0 / len(classes)
    return probes


def stage_cnn(args, records, classes, class_to_index) -> Dict[str, object]:
    train_records = by_split(records, "train")
    if args.background_augment_fraction < 0.0 or args.background_augment_fraction > 1.0:
        raise ValueError("--background-augment-fraction must be between 0 and 1")
    if args.background_augment_fraction > 0.0:
        import random
        images_root = os.path.join(args.raw, "images")
        per_class = max(1, int(round(100 * args.background_augment_fraction)))
        selected = _subset_per_class(train_records, per_class, seed=args.seed + 31)
        patch_bank = stress.collect_background_patches(
            _subset_per_class(train_records, min(6, len(train_records)), seed=args.seed + 32),
            images_root, random.Random(args.seed + 33), max_sources=40,
        )
        augmented = stress.build_variant_set(
            selected, images_root, os.path.join(args.work, "background_augment"),
            "background", seed=args.seed + 34, patches=patch_bank,
        )
        generated_root = os.path.join(args.work, "background_augment", "color")
        for row in augmented:
            row["root_override"] = generated_root
        train_records = train_records + augmented
        _log(f"cnn background augmentation: added {len(augmented)} training-only samples")
    config = cnn.TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        max_seconds=args.max_seconds,
    )
    _log(
        f"cnn: {len(train_records)} train (including optional augmentation) / "
        f"{len(by_split(records, 'val'))} val images, {config.epochs} epochs, batch {config.batch_size}"
    )
    return cnn.train(
        train_records,
        by_split(records, "val"),
        os.path.join(args.raw, "images"),
        class_to_index,
        os.path.join(args.work, "cnn"),
        config=config,
    )


def stage_stress(args, records, classes, class_to_index) -> Dict[str, object]:
    """Render the lighting and background stress sets of the test split."""
    images_root = os.path.join(args.raw, "images")
    test_records = by_split(records, "test")
    manifest: Dict[str, object] = {}

    import random

    rng = random.Random(args.seed + 11)
    patch_bank = stress.collect_background_patches(
        _subset_per_class(by_split(records, "train"), 6), images_root, rng, max_sources=40
    )
    _log(f"stress: collected {len(patch_bank)} background patches")

    for kind in stress.VARIANT_KINDS:
        rows_path = os.path.join(args.work, f"stress_{kind}_manifest.json")
        if os.path.isfile(rows_path) and not args.force:
            with open(rows_path, encoding="utf-8") as handle:
                rows = json.load(handle)
            _log(f"stress {kind}: {len(rows)} images cached")
        else:
            started = time.time()
            rows = stress.build_variant_set(
                test_records,
                images_root,
                os.path.join(args.work, f"stress_{kind}"),
                kind,
                seed=args.seed,
                patches=patch_bank,
            )
            with open(rows_path, "w", encoding="utf-8") as handle:
                json.dump(rows, handle)
            _log(f"stress {kind}: wrote {len(rows)} images in {time.time() - started:.1f}s")
        manifest[kind] = rows
    return manifest


def _stress_features(args, rows, class_to_index, kind) -> Tuple[np.ndarray, np.ndarray]:
    target = os.path.join(args.work, f"features_stress_{kind}.npz")
    if os.path.isfile(target) and not args.force:
        return _load_features(target)
    started = time.time()
    matrix, labels, kept, stats = classical.build_feature_matrix(
        rows,
        os.path.join(args.work, f"stress_{kind}"),
        class_to_index,
        region="full",
        variant="color",
    )
    np.savez_compressed(target, X=matrix, y=labels, stats=json.dumps(stats))
    _log(f"stress {kind} features: {matrix.shape} in {time.time() - started:.1f}s")
    return matrix, labels


def stage_evaluate(args, records, classes, class_to_index, feature_paths) -> Dict[str, object]:
    """Score the CNN and the classical models on test and on both stress sets."""
    work = args.work
    checkpoint = os.path.join(work, "cnn", "mobilenet_v3_small.pt")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            "no finished CNN checkpoint; run the cnn stage to completion first"
        )
    model, payload = cnn.load_checkpoint(checkpoint)
    images_root = os.path.join(args.raw, "images")
    test_records = by_split(records, "test")

    results: Dict[str, object] = {}
    started = time.time()
    y_true, y_pred = cnn.predict_records(
        model, test_records, images_root, class_to_index, size=payload["size"],
        tta=getattr(args, "tta", False),
    )
    results["cnn"] = {"clean": metrics.summarise(y_true, y_pred, classes)}
    _log(
        f"cnn clean: acc={results['cnn']['clean']['accuracy']:.4f} "
        f"macro_f1={results['cnn']['clean']['macro_f1']:.4f} ({time.time() - started:.1f}s)"
    )

    X_train, y_train = _load_features(feature_paths["full_train"])
    for name in classical.MODEL_NAMES:
        fitted = classical.make_model(name, seed=args.seed)
        fitted.fit(X_train, y_train)
        with np.load(os.path.join(work, f"classical_{name}.npz"), allow_pickle=False) as cached:
            results[name] = {
                "clean": metrics.summarise(y_test_from(feature_paths), cached["test_pred"], classes)
            }
        results[name]["_model"] = fitted

    for kind in stress.VARIANT_KINDS:
        rows_path = os.path.join(work, f"stress_{kind}_manifest.json")
        if not os.path.isfile(rows_path):
            raise FileNotFoundError(f"stress set {kind} has not been built; run the stress stage")
        with open(rows_path, encoding="utf-8") as handle:
            rows = json.load(handle)
        started = time.time()
        stress_true, stress_pred = cnn.predict_records(
            model, rows, os.path.join(work, f"stress_{kind}"), class_to_index,
            size=payload["size"], tta=getattr(args, "tta", False),
        )
        results["cnn"][kind] = metrics.summarise(stress_true, stress_pred, classes)
        _log(
            f"cnn {kind}: acc={results['cnn'][kind]['accuracy']:.4f} "
            f"macro_f1={results['cnn'][kind]['macro_f1']:.4f} ({time.time() - started:.1f}s)"
        )

        X_stress, y_stress = _stress_features(args, rows, class_to_index, kind)
        for name in classical.MODEL_NAMES:
            prediction = results[name]["_model"].predict(X_stress)
            results[name][kind] = metrics.summarise(y_stress, prediction, classes)
            _log(
                f"{name} {kind}: acc={results[name][kind]['accuracy']:.4f} "
                f"macro_f1={results[name][kind]['macro_f1']:.4f}"
            )

    for name in classical.MODEL_NAMES:
        results[name].pop("_model", None)
    return results


def y_test_from(feature_paths) -> np.ndarray:
    _, y_test = _load_features(feature_paths["full_test"])
    return y_test


def stage_figures(args, records, classes, class_to_index, evaluation, probes) -> Dict[str, str]:
    work = args.work
    results_dir = args.results
    os.makedirs(results_dir, exist_ok=True)
    written: Dict[str, str] = {}

    if evaluation:
        for name in ("cnn", "logreg"):
            if name in evaluation:
                written[f"confusion_{name}"] = figures.confusion_figure(
                    np.asarray(evaluation[name]["clean"]["confusion"]),
                    classes,
                    os.path.join(results_dir, f"confusion_{name}.png"),
                    f"{name} on the held-out test split (row-normalised)",
                )

        history_path = os.path.join(work, "cnn", "training_history.json")
        if os.path.isfile(history_path):
            with open(history_path, encoding="utf-8") as handle:
                history = json.load(handle)["history"]
            written["training_curves"] = figures.training_curve_figure(
                history, os.path.join(results_dir, "training_curves.png")
            )

        flat: Dict[str, Dict[str, float]] = {}
        for model_name, conditions in evaluation.items():
            for condition, scores in conditions.items():
                flat[f"{model_name}|{condition}"] = {
                    "model": model_name,
                    "condition": condition,
                    "accuracy": scores["accuracy"],
                }
        written["model_comparison"] = figures.comparison_figure(
            flat, os.path.join(results_dir, "model_comparison.png")
        )

    example = by_split(records, "test")[0]
    images_root = os.path.join(args.raw, "images")
    colour = image_data.load_rgb(os.path.join(images_root, "color", example["path"]))
    seg_file = classical.segmented_path(images_root, example["path"])
    if seg_file:
        segmented = image_data.load_rgb(seg_file)
        mask = image_data.leaf_mask(segmented)
        background = (colour * (~mask)[..., None]).astype(np.uint8)
        written["region_example"] = figures.region_figure(
            colour,
            segmented,
            background,
            os.path.join(results_dir, "region_example.png"),
            example["class_name"],
        )
    return written


def _markdown_table(rows: List[List[str]], header: List[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def stage_report(args, records, classes, class_to_index, evaluation, probes) -> str:
    results_dir = args.results
    os.makedirs(results_dir, exist_ok=True)

    summary: Dict[str, object] = {"classes": classes, "n_classes": len(classes)}
    summary["evaluation"] = _serialise(evaluation)
    summary["region_probes"] = _serialise(probes)
    history_path = os.path.join(args.work, "cnn", "training_history.json")
    if os.path.isfile(history_path):
        with open(history_path, encoding="utf-8") as handle:
            summary["cnn_training"] = json.load(handle)
    with open(os.path.join(results_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    sections: List[str] = ["# Measured results", ""]
    if evaluation:
        conditions = ["clean"] + [kind for kind in stress.VARIANT_KINDS if kind in evaluation.get("cnn", {})]
        rows = []
        for name in ("cnn", "logreg", "knn"):
            if name not in evaluation:
                continue
            for condition in conditions:
                if condition not in evaluation[name]:
                    continue
                scores = evaluation[name][condition]
                rows.append(
                    [
                        name,
                        condition,
                        f"{scores['accuracy']:.4f}",
                        f"{scores['macro_f1']:.4f}",
                        f"{scores['macro_precision']:.4f}",
                        f"{scores['macro_recall']:.4f}",
                        str(scores["n_samples"]),
                    ]
                )
        sections += [
            "## Accuracy by model and condition",
            "",
            _markdown_table(
                rows,
                ["model", "condition", "accuracy", "macro F1", "macro precision", "macro recall", "n"],
            ),
            "",
        ]

    if evaluation and "cnn" in evaluation:
        rows = [
            [
                f"`{row['label']}`",
                f"{row['precision']:.3f}",
                f"{row['recall']:.3f}",
                f"{row['f1']:.3f}",
                str(row["support"]),
            ]
            for row in evaluation["cnn"]["clean"]["per_class"]
        ]
        sections += [
            "## Per-class scores, CNN on the test split",
            "",
            _markdown_table(rows, ["class", "precision", "recall", "F1", "support"]),
            "",
        ]

    if probes:
        sections += [
            "## Region probes (logistic regression on colour/texture descriptors)",
            "",
            f"Chance accuracy is 1/{len(classes)} = {probes['chance_accuracy']:.4f}.",
            "",
            _markdown_table(
                [
                    [
                        region,
                        f"{probes[region]['accuracy']:.4f}",
                        f"{probes[region]['macro_f1']:.4f}",
                        str(probes[region]["n_samples"]),
                    ]
                    for region in ("leaf", "background")
                ],
                ["region", "accuracy", "macro F1", "n"],
            ),
            "",
        ]

    text = "\n".join(sections)
    path = os.path.join(results_dir, "tables.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    _log(f"report written to {path}")
    return path


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download PlantVillage and build the split")
    fetch.add_argument("--out", default="data/raw")
    fetch.add_argument("--train-cap", type=int, default=splits.SplitCaps.train_cap)
    fetch.add_argument("--val-cap", type=int, default=splits.SplitCaps.val_cap)
    fetch.add_argument("--test-cap", type=int, default=splits.SplitCaps.test_cap)
    fetch.add_argument("--seed", type=int, default=42)

    run = sub.add_parser("run", help="features, classical baselines, CNN, evaluation")
    run.add_argument("--raw", default="data/raw")
    run.add_argument("--work", default="data/output")
    run.add_argument("--results", default="docs/results")
    run.add_argument("--epochs", type=int, default=6)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--probe-train-per-class", type=int, default=40)
    run.add_argument("--tta", action="store_true",
                     help="average the logits of the image and its horizontal flip at inference")
    run.add_argument("--background-augment-fraction", type=float, default=0.0,
                     help="add this fraction of a 100-per-class training subset as background-swapped samples; validation/test remain untouched")
    run.add_argument("--max-seconds", type=float, default=None,
                     help="stop after this many seconds and keep a resumable checkpoint")
    run.add_argument("--stages", default="features,classical,probes,cnn,evaluate,figures,report")
    run.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        from . import fetch_data

        return fetch_data.main(
            [
                "--out", args.out,
                "--train-cap", str(args.train_cap),
                "--val-cap", str(args.val_cap),
                "--test-cap", str(args.test_cap),
                "--seed", str(args.seed),
            ]
        )

    stages = [name.strip() for name in args.stages.split(",") if name.strip()]
    records, classes, class_to_index = load_records(args.raw)
    _log(f"loaded {len(records)} manifest rows, {len(classes)} classes")

    needs_features = any(
        name in stages for name in ("features", "classical", "probes", "stress", "evaluate")
    )
    feature_paths = (
        stage_features(args, records, classes, class_to_index) if needs_features else {}
    )

    if "classical" in stages:
        result = stage_classical(args, records, classes, class_to_index, feature_paths)
        with open(os.path.join(args.work, "classical_results.json"), "w", encoding="utf-8") as handle:
            json.dump(_serialise(result), handle, indent=2)

    if "probes" in stages:
        probes = stage_probes(args, records, classes, class_to_index, feature_paths)
        with open(os.path.join(args.work, "probes_results.json"), "w", encoding="utf-8") as handle:
            json.dump(_serialise(probes), handle, indent=2)

    if "cnn" in stages:
        outcome = stage_cnn(args, records, classes, class_to_index)
        if not outcome.get("completed"):
            _log("cnn training is not finished; rerun the same command to continue")
            return 0

    if "stress" in stages:
        stage_stress(args, records, classes, class_to_index)

    evaluation = None
    probes = None
    if "evaluate" in stages or "figures" in stages or "report" in stages:
        probes_path = os.path.join(args.work, "probes_results.json")
        if os.path.isfile(probes_path):
            with open(probes_path, encoding="utf-8") as handle:
                probes = json.load(handle)
    if "evaluate" in stages:
        evaluation = stage_evaluate(args, records, classes, class_to_index, feature_paths)
        with open(os.path.join(args.work, "evaluation_results.json"), "w", encoding="utf-8") as handle:
            json.dump(_serialise(evaluation), handle, indent=2)
    elif "figures" in stages or "report" in stages:
        evaluation_path = os.path.join(args.work, "evaluation_results.json")
        if os.path.isfile(evaluation_path):
            with open(evaluation_path, encoding="utf-8") as handle:
                evaluation = json.load(handle)

    if "figures" in stages:
        written = stage_figures(args, records, classes, class_to_index, evaluation, probes)
        for name, path in written.items():
            _log(f"figure {name}: {path}")

    if "report" in stages:
        stage_report(args, records, classes, class_to_index, evaluation, probes)

    return 0


def _serialise(payload):
    """JSON-safe copy of a result tree (numpy arrays and scalars become lists)."""
    if isinstance(payload, dict):
        return {key: _serialise(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_serialise(value) for value in payload]
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, (np.floating, np.integer)):
        return payload.item()
    return payload


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
