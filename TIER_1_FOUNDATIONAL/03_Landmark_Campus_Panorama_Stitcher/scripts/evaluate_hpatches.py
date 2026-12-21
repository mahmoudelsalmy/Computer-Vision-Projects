"""Real-data evaluation of the panorama stitcher on HPatches viewpoint sequences.

HPatches (Balntas et al., CVPR 2017) provides 59 ``v_*`` sequences: six real
photographs of the same scene taken from different viewpoints, plus a ground
truth homography ``H_1_i`` that maps image 1 onto image ``i``. That makes two
things measurable on real photographs:

* **Pairwise alignment** - the stitcher's own feature matching and RANSAC
  homography are compared with the recorded ground truth homography.
* **Panorama alignment** - the six views are stitched, and the resulting
  transforms are compared with the transforms implied by the ground truth.
  A second panorama is built by placing the same photographs at the ground
  truth geometry, and the stitched result is scored against it (PSNR/SSIM).

The dataset is not committed. Download ``hpatches-sequences-release.zip`` from
https://github.com/hpatches/hpatches-dataset (MIT licence, mirror:
https://huggingface.co/datasets/vbalnt/hpatches), extract the sequences you want,
and point ``--data-root`` at the folder that contains them.

Usage (from the project directory):

    python scripts/evaluate_hpatches.py --data-root /path/to/hpatches-sequences-release
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.metrics import psnr, ssim  # noqa: E402
from src.errors import StitchingError  # noqa: E402
from src.features import DEFAULT_N_FEATURES, DEFAULT_RATIO, detect_features, match_features  # noqa: E402
from src.homography import (  # noqa: E402
    DEFAULT_RANSAC_THRESHOLD,
    estimate_homography,
    transform_points,
)
from src.stitch import stitch_images  # noqa: E402
from src.warp import blend, compute_canvas, to_uint8, warp_image  # noqa: E402

DATASET = {
    "name": "HPatches - viewpoint sequences (v_*)",
    "url": "https://github.com/hpatches/hpatches-dataset",
    "mirror": "https://huggingface.co/datasets/vbalnt/hpatches",
    "licence": "MIT",
    "citation": (
        "V. Balntas, K. Lenc, A. Vedaldi, K. Mikolajczyk. HPatches: A benchmark and "
        "evaluation of handcrafted and learned local descriptors. CVPR 2017."
    ),
    "ground_truth": "H_1_i maps points in image 1 onto image i for i = 2..6",
}

DEFAULT_SEQUENCES = [
    "v_bricks",
    "v_courses",
    "v_graffiti",
    "v_london",
    "v_posters",
    "v_underground",
    "v_wall",
    "v_yard",
]
VIEWS_PER_SEQUENCE = 6
REPROJECTION_GRID = 25
CORRECTNESS_THRESHOLD_PX = 5.0
PAIR_THRESHOLD_PX = 3.0


def load_sequence(data_root: Path, name: str, max_dim: int | None = None) -> tuple[list, dict, list]:
    """Load the six views of one sequence, its ground truth, and each view's scale.

    The recorded images are 1380x914. ``max_dim`` shrinks the longest side of
    every view so a six-view canvas stays inside a modest memory budget; the
    returned scale factors let the ground truth homographies be rescaled to match.
    """
    sequence_dir = Path(data_root) / name
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"sequence folder not found: {sequence_dir}")
    images = []
    scales = []
    for index in range(1, VIEWS_PER_SEQUENCE + 1):
        path = sequence_dir / f"{index}.ppm"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read {path}")
        height, width = image.shape[:2]
        scale = 1.0
        if max_dim is not None and max_dim > 0 and max(height, width) > max_dim:
            scale = max_dim / float(max(height, width))
            image = cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        images.append(image)
        scales.append(scale)
    truth = {}
    for index in range(2, VIEWS_PER_SEQUENCE + 1):
        matrix = np.loadtxt(sequence_dir / f"H_1_{index}", dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"unexpected ground truth shape {matrix.shape} in {sequence_dir}")
        truth[index] = matrix / matrix[2, 2]
    return images, truth, scales


def scale_matrix(scale: float) -> np.ndarray:
    """3x3 matrix that rescales pixel coordinates by ``scale``."""
    return np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def ground_truth_transforms(truth: dict, scales: list) -> list:
    """Ground truth image-i-to-image-1 transforms, matching the stitcher's output.

    ``H_1_i`` maps image 1 onto image i. Inverting it gives image i to image 1,
    and the per-view scales conjugate it into the resized pixel coordinates.
    """
    reference_scale = scale_matrix(scales[0])
    transforms = [np.eye(3, dtype=np.float64)]
    for index in range(1, len(scales)):
        to_reference = np.linalg.inv(truth[index + 1])
        transforms.append(scale_matrix(scales[index]) @ to_reference @ np.linalg.inv(reference_scale))
    return transforms


def grid_errors(estimated: np.ndarray, expected: np.ndarray, size: tuple[int, int]) -> tuple[float, float, float]:
    """Mean/max displacement (px) and fraction within PAIR_THRESHOLD_PX on a grid."""
    width, height = size
    axis_x = np.linspace(0.0, width - 1.0, REPROJECTION_GRID)
    axis_y = np.linspace(0.0, height - 1.0, REPROJECTION_GRID)
    grid = np.stack(np.meshgrid(axis_x, axis_y), axis=-1).reshape(-1, 2)
    moved = transform_points(estimated, grid)
    reference = transform_points(expected, grid)
    distances = np.linalg.norm(moved - reference, axis=1)
    return (
        float(distances.mean()),
        float(distances.max()),
        float((distances <= PAIR_THRESHOLD_PX).mean()),
    )


def evaluate_pairs(
    images: list, transforms: list, ratio: float, n_features: int, ransac_threshold: float
) -> list:
    """Estimate every image-i-to-image-1 homography and compare it with truth."""
    reference = detect_features(images[0], n_features=n_features)
    records = []
    for index in range(1, len(images)):
        record = {"view": index + 1, "success": False}
        try:
            moving = detect_features(images[index], n_features=n_features)
            correspondence = match_features(moving, reference, ratio=ratio)
            estimated = estimate_homography(correspondence, ransac_threshold=ransac_threshold)
        except StitchingError as error:
            record["error"] = str(error)
            records.append(record)
            continue
        mean_px, max_px, within = grid_errors(
            estimated.matrix, transforms[index], images[index].shape[:2][::-1]
        )
        record.update(
            {
                "success": True,
                "matches": estimated.matches,
                "inliers": estimated.inliers,
                "inlier_ratio": round(estimated.inlier_ratio, 4),
                "reprojection_mean_px": round(mean_px, 3),
                "reprojection_max_px": round(max_px, 3),
                "within_3px": round(within, 4),
            }
        )
        records.append(record)
    return records


def reference_panorama(images: list, transforms: list, canvas) -> tuple[np.ndarray, np.ndarray]:
    """Place every view at the ground truth geometry on the stitcher's own canvas."""
    warps = []
    masks = []
    coverage = np.zeros((canvas.height, canvas.width), dtype=np.uint16)
    for image, matrix in zip(images, transforms):
        warped, mask = warp_image(image, matrix, canvas)
        warps.append(warped)
        masks.append(mask)
        coverage += (mask > 0).astype(np.uint16)
    return to_uint8(blend(warps, masks, method="feather")), coverage


def evaluate_sequence(
    data_root: Path,
    name: str,
    blend_method: str,
    ratio: float,
    n_features: int,
    ransac_threshold: float,
    max_dim: int | None,
) -> dict:
    """Run the stitcher on one real sequence and score it against the ground truth."""
    images, truth, scales = load_sequence(data_root, name, max_dim=max_dim)
    transforms = ground_truth_transforms(truth, scales)
    record = {
        "sequence": name,
        "views": len(images),
        "view_size": [int(images[0].shape[1]), int(images[0].shape[0])],
        "view_scale": round(scales[0], 4),
        "pairwise": evaluate_pairs(images, transforms, ratio, n_features, ransac_threshold),
        "success": False,
    }

    started = time.perf_counter()
    try:
        result = stitch_images(
            images,
            blend_method=blend_method,
            ratio=ratio,
            n_features=n_features,
            ransac_threshold=ransac_threshold,
            crop=False,
        )
    except StitchingError as error:
        record["seconds"] = round(time.perf_counter() - started, 3)
        record["error"] = str(error)
        return record
    record["seconds"] = round(time.perf_counter() - started, 3)

    canvas = compute_canvas(transforms, [(image.shape[1], image.shape[0]) for image in images])
    reference, reference_coverage = reference_panorama(images, transforms, result.canvas)

    errors = []
    for index in range(1, len(images)):
        width, height = images[index].shape[1], images[index].shape[0]
        mean_px, max_px, _ = grid_errors(result.homographies[index], transforms[index], (width, height))
        errors.append((mean_px, max_px))
    mean_error = float(np.mean([error[0] for error in errors])) if errors else 0.0
    max_error = float(np.max([error[1] for error in errors])) if errors else 0.0

    estimated_coverage = result.coverage > 0
    truth_coverage = reference_coverage > 0
    overlap = reference_coverage >= 2
    kernel = np.ones((5, 5), dtype=np.uint8)
    measured = cv2.erode(overlap.astype(np.uint8), kernel).astype(bool) & estimated_coverage
    if measured.sum() < 100:
        measured = overlap & estimated_coverage
    scored = measured.sum() >= 100

    record.update(
        {
            "success": True,
            "panorama_size": [int(result.panorama.shape[1]), int(result.panorama.shape[0])],
            "pairs": [
                {
                    "left": report.left,
                    "right": report.right,
                    "matches": report.matches,
                    "inliers": report.inliers,
                    "inlier_ratio": round(report.inlier_ratio, 4),
                }
                for report in result.pairs
            ],
            "reprojection_mean_px": round(mean_error, 3),
            "reprojection_max_px": round(max_error, 3),
            "correct": bool(mean_error <= CORRECTNESS_THRESHOLD_PX),
            "coverage_completeness": round(
                float((estimated_coverage & truth_coverage).sum() / max(1, truth_coverage.sum())), 4
            ),
            "truth_canvas_size": [int(canvas.width), int(canvas.height)],
        }
    )
    if scored:
        record["psnr_overlap_db"] = round(psnr(reference, result.panorama, measured), 3)
        record["ssim_overlap"] = round(ssim(reference, result.panorama, measured), 4)
        record["overlap_pixels"] = int(measured.sum())
    else:
        record["error"] = "too few pixels in the ground truth overlap region to score"
    return record


def summarise(records: list) -> dict:
    """Aggregate per-sequence records into one summary block."""
    successes = [record for record in records if record["success"]]
    scored = [record for record in successes if "psnr_overlap_db" in record]
    pairs = [pair for record in records for pair in record["pairwise"]]
    pair_ok = [pair for pair in pairs if pair["success"]]

    def _mean(values):
        return float(np.mean(values)) if values else float("nan")

    def _std(values):
        return float(np.std(values)) if values else float("nan")

    return {
        "sequences": len(records),
        "stitched": len(successes),
        "scored": len(scored),
        "within_5px": sum(1 for record in successes if record["correct"]),
        "reprojection_mean_px": round(_mean([record["reprojection_mean_px"] for record in successes]), 3),
        "reprojection_median_px": round(
            float(np.median([record["reprojection_mean_px"] for record in successes])) if successes else float("nan"), 3
        ),
        "reprojection_max_px": round(
            max((record["reprojection_max_px"] for record in successes), default=float("nan")), 3
        ),
        "psnr_overlap_db_mean": round(_mean([record["psnr_overlap_db"] for record in scored]), 3),
        "psnr_overlap_db_std": round(_std([record["psnr_overlap_db"] for record in scored]), 3),
        "ssim_overlap_mean": round(_mean([record["ssim_overlap"] for record in scored]), 4),
        "ssim_overlap_std": round(_std([record["ssim_overlap"] for record in scored]), 4),
        "coverage_completeness_mean": round(_mean([record["coverage_completeness"] for record in successes]), 4),
        "seconds_mean": round(_mean([record.get("seconds", 0.0) for record in records]), 3),
        "pairs": len(pairs),
        "pairs_estimated": len(pair_ok),
        "pairs_within_3px": sum(1 for pair in pair_ok if pair["within_3px"] >= 0.95),
        "pair_reprojection_median_px": round(
            float(np.median([pair["reprojection_mean_px"] for pair in pair_ok])) if pair_ok else float("nan"), 3
        ),
        "pair_reprojection_mean_px": round(_mean([pair["reprojection_mean_px"] for pair in pair_ok]), 3),
        "pair_reprojection_max_px": round(
            max((pair["reprojection_max_px"] for pair in pair_ok), default=float("nan")), 3
        ),
        "pair_inlier_ratio_mean": round(_mean([pair["inlier_ratio"] for pair in pair_ok]), 4),
        "failures": [
            {"sequence": record["sequence"], "error": record.get("error", "")}
            for record in records
            if not record["success"]
        ],
        "pair_failures": [
            {"sequence": record["sequence"], "view": pair["view"], "error": pair.get("error", "")}
            for record in records
            for pair in record["pairwise"]
            if not pair["success"]
        ],
    }


def export_figures(records: list, data_root: Path, output_dir: Path, sequences: list, max_dim: int | None = None) -> list:
    """Write one panorama per exported sequence.

    Only the stitched output is written. The HPatches photographs are the
    dataset authors' images, not this repository's: its MIT licence covers the
    code and the documentation, and it is not a licence to redistribute those
    photographs. The panorama is a figure derived from them by this code, so it
    is what the README shows; the source views stay in the dataset download.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for record in records:
        if record["sequence"] not in sequences or not record["success"]:
            continue
        images, _, _ = load_sequence(data_root, record["sequence"], max_dim=max_dim)
        result = stitch_images(images, blend_method="feather", crop=True)
        panorama_path = output_dir / f"{record['sequence']}_panorama.jpg"
        cv2.imwrite(str(panorama_path), result.panorama)
        written.append(str(panorama_path.relative_to(PROJECT_ROOT)))
    return written


def evaluate_isolated(arguments) -> list:
    """Evaluate one sequence per child process and return the merged records.

    A six-view panorama of full-resolution photographs needs more than a
    gigabyte if every view is held in memory at once, so each sequence runs in
    its own process and only its JSON record comes back.
    """
    records = []
    with tempfile.TemporaryDirectory() as workspace:
        for name in arguments.sequences:
            target = Path(workspace) / f"{name}.json"
            command = [
                sys.executable,
                str(Path(__file__)),
                "--data-root",
                str(arguments.data_root),
                "--sequences",
                name,
                "--output",
                str(target),
                "--no-figures",
                "--no-isolate",
                "--quiet",
                "--max-dim",
                str(arguments.max_dim),
                "--ratio",
                str(arguments.ratio),
                "--features",
                str(arguments.features),
                "--ransac-threshold",
                str(arguments.ransac_threshold),
                "--blends",
                *arguments.blends,
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode != 0 or not target.exists():
                for blend_method in arguments.blends:
                    records.append(
                        {
                            "blend": blend_method,
                            "sequence": name,
                            "views": 0,
                            "success": False,
                            "pairwise": [],
                            "error": (completed.stderr or "child process failed").strip().splitlines()[-1],
                        }
                    )
                continue
            payload = json.loads(target.read_text(encoding="utf-8"))
            for blend_method in arguments.blends:
                block = payload["results"].get(blend_method, {})
                for record in block.get("sequences", []):
                    record["blend"] = blend_method
                    records.append(record)
            if not arguments.quiet:
                block = payload["results"].get(arguments.blends[0], {}).get("summary", {})
                print(f"evaluated {name}: {block}", flush=True)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HPatches real-data evaluation for the panorama stitcher.")
    parser.add_argument("--data-root", type=Path, required=True, help="folder holding the extracted v_* sequences")
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=DEFAULT_SEQUENCES,
        help=f"sequences to evaluate (default: {' '.join(DEFAULT_SEQUENCES)})",
    )
    parser.add_argument("--ratio", type=float, default=DEFAULT_RATIO, help="Lowe ratio-test threshold (default: 0.75)")
    parser.add_argument(
        "--features", type=int, default=DEFAULT_N_FEATURES, help="ORB features per view (default: 4000)"
    )
    parser.add_argument(
        "--ransac-threshold", type=float, default=DEFAULT_RANSAC_THRESHOLD, help="RANSAC threshold (default: 4.0)"
    )
    parser.add_argument(
        "--blends", nargs="+", default=["feather"], choices=["feather", "multiband"], help="blend methods to score"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "results" / "hpatches.json",
        help="where to write the JSON report",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=800,
        help="downscale each view to this longest side before stitching; 0 keeps the original 1380x914 (default: 800)",
    )
    parser.add_argument(
        "--figure-sequences",
        nargs="*",
        default=["v_london", "v_bricks"],
        help="sequences whose panorama is exported as a JPEG (default: v_london v_bricks)",
    )
    parser.add_argument("--no-figures", action="store_true", help="skip exporting example panoramas")
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="evaluate every sequence in this process instead of one child process per sequence",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-sequence progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    records = []
    if not arguments.no_isolate and len(arguments.sequences) > 1:
        records = evaluate_isolated(arguments)
    for name in ([] if records else arguments.sequences):
        for blend_method in arguments.blends:
            record = {"blend": blend_method}
            record.update(
                evaluate_sequence(
                    arguments.data_root,
                    name,
                    blend_method,
                    arguments.ratio,
                    arguments.features,
                    arguments.ransac_threshold,
                    arguments.max_dim,
                )
            )
            records.append(record)
            if not arguments.quiet:
                if record["success"] and "psnr_overlap_db" in record:
                    print(
                        f"[{blend_method}] {name}: stitched {record['panorama_size'][0]}x{record['panorama_size'][1]}, "
                        f"reproj {record['reprojection_mean_px']:.2f} px, "
                        f"psnr {record['psnr_overlap_db']:.2f} dB, ssim {record['ssim_overlap']:.3f}",
                        flush=True,
                    )
                else:
                    print(f"[{blend_method}] {name}: {record.get('error', 'failed')}", flush=True)

    results = {}
    for blend_method in arguments.blends:
        subset = [record for record in records if record["blend"] == blend_method]
        results[blend_method] = {"summary": summarise(subset), "sequences": subset}

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]),
        "dataset": DATASET,
        "sequences": arguments.sequences,
        "config": {
            "ratio": arguments.ratio,
            "features": arguments.features,
            "ransac_threshold": arguments.ransac_threshold,
            "blends": arguments.blends,
            "max_dim": arguments.max_dim,
            "reprojection_grid": REPROJECTION_GRID,
            "correctness_threshold_px": CORRECTNESS_THRESHOLD_PX,
            "pair_threshold_px": PAIR_THRESHOLD_PX,
        },
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "results": results,
    }

    if not arguments.no_figures:
        payload["figures"] = export_figures(
            [record for record in records if record["blend"] == arguments.blends[0]],
            arguments.data_root,
            PROJECT_ROOT / "docs" / "results" / "hpatches",
            arguments.figure_sequences,
            arguments.max_dim,
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {arguments.output}")

    print()
    print("| Blend | Sequences | Stitched | Within 5 px | Mean reproj. (px) | PSNR overlap (dB) | SSIM overlap | Coverage |")
    print("|---|---|---|---|---|---|---|---|")
    for blend_method, block in results.items():
        summary = block["summary"]
        print(
            f"| {blend_method} | {summary['sequences']} | {summary['stitched']}/{summary['sequences']} "
            f"| {summary['within_5px']}/{summary['sequences']} "
            f"| {summary['reprojection_mean_px']:.2f} "
            f"| {summary['psnr_overlap_db_mean']:.2f} +/- {summary['psnr_overlap_db_std']:.2f} "
            f"| {summary['ssim_overlap_mean']:.3f} +/- {summary['ssim_overlap_std']:.3f} "
            f"| {summary['coverage_completeness_mean'] * 100:.1f}% |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
