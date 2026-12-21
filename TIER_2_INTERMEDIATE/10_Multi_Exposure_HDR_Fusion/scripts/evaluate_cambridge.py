"""Real-data evaluation of the HDR fusion on the Cambridge deghosting dataset.

The dataset (Karađuzović-Hadžiabdić, Hasic Telalovic and Mantiuk, University of
Cambridge, DOI 10.17863/CAM.6881, CC BY 4.0) provides, for every scene, a test
exposure stack captured with motion and misalignment and a motion-free
**reference stack** of the same scene. The reference stack is the closest thing
real data offers to a ground truth: fusing it with the same pipeline gives the
result the tool would produce if the scene had been still.

Measured here, per scene:

* **Radiance error** - log RMSE in stops between the radiance map from the
  ghosted stack and the radiance map from the reference stack, after fitting one
  global scale (the merge's absolute scale is not observable from a bracket).
* **Display error** - PSNR between the two tone-mapped outputs.
* **Clipping** - highlight and shadow clipping in the fused output, in the
  reference output, and in the mid exposure of the bracket.

The dataset is not committed. Its JPEG stacks are 8-bit files that carry real
EXIF exposure times, which is what the pipeline reads.

Usage (from the project directory):

    python scripts/evaluate_cambridge.py --data-root /path/to/exposure_stacks
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hdr_fusion.exposure import resolve_exposures  # noqa: E402
from hdr_fusion.io import load_images, luminance  # noqa: E402
from hdr_fusion.metrics import clipping_fractions, log_error_stats, psnr, range_in_stops  # noqa: E402
from hdr_fusion.pipeline import fuse  # noqa: E402

DATASET = {
    "name": "Multi-exposure image stacks for testing HDR deghosting methods",
    "doi": "10.17863/CAM.6881",
    "authors": "K. Karaduzovic-Hadziabdic, J. Hasic Telalovic, R. K. Mantiuk",
    "publisher": "Apollo, University of Cambridge",
    "licence": "CC BY 4.0",
    "url": "https://www.repository.cam.ac.uk/handle/1810/261766",
    "notes": (
        "Test stacks (with motion) and motion-free reference stacks of the same scenes. "
        "Only the JPEG stacks of image set 1 are used; the raw .CR2 files and the "
        "other image sets were not downloaded."
    ),
}

GHOST_PATTERN = re.compile(r"^(?P<stem>.+?)_(?P<index>\d)(?:gt\d+)?$")
REFERENCE_PATTERN = re.compile(r"^(?P<stem>.+?)_gt(?P<index>\d+)$")


def find_scenes(data_root: Path) -> list:
    """Find scene folders holding a ghosted stack and a reference stack of JPEGs."""
    scenes = []
    for jpg_dir in sorted(Path(data_root).rglob("jpg")) + sorted(Path(data_root).rglob("JPG")):
        ghosted = {}
        reference = {}
        for path in sorted(jpg_dir.glob("*.jpg")) + sorted(jpg_dir.glob("*.JPG")):
            stem = path.stem
            match = REFERENCE_PATTERN.match(stem)
            if match:
                reference.setdefault(match.group("stem"), {})[int(match.group("index"))] = path
                continue
            match = GHOST_PATTERN.match(stem)
            if match:
                ghosted.setdefault(match.group("stem"), {})[int(match.group("index"))] = path
        for stem in sorted(ghosted):
            if stem in reference and len(ghosted[stem]) >= 2 and len(reference[stem]) == len(ghosted[stem]):
                scenes.append(
                    {
                        "name": f"{jpg_dir.parent.name}/{stem}",
                        "ghosted": [ghosted[stem][key] for key in sorted(ghosted[stem])],
                        "reference": [reference[stem][key] for key in sorted(reference[stem])],
                    }
                )
    return scenes


def downscale(codes: list, max_dim: int) -> list:
    """Shrink every frame so its longest side is ``max_dim`` (0 keeps the file size)."""
    if not max_dim or max_dim <= 0:
        return codes
    height, width = codes[0].shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return codes
    scale = max_dim / float(longest)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return [cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in codes]


def evaluate_scene(scene: dict, method: str, max_dim: int = 0) -> dict:
    """Fuse the ghosted and the reference stacks and compare the two results."""
    record = {"scene": scene["name"], "frames": len(scene["ghosted"]), "success": False}
    started = time.perf_counter()

    bracket = resolve_exposures([str(path) for path in scene["ghosted"]])
    reference_bracket = resolve_exposures([str(path) for path in scene["reference"]])
    ghosted_codes = downscale(load_images(bracket.paths), max_dim)
    reference_codes = downscale(load_images(reference_bracket.paths), max_dim)

    radiance, display, merge, params = fuse(ghosted_codes, bracket.times, method=method)
    reference_radiance, reference_display, reference_merge, _ = fuse(
        reference_codes, reference_bracket.times, method=method
    )

    error = log_error_stats(radiance, reference_radiance)
    mid = ghosted_codes[len(ghosted_codes) // 2]
    record.update(
        {
            "success": True,
            "seconds": round(time.perf_counter() - started, 3),
            "image_size": [int(ghosted_codes[0].shape[1]), int(ghosted_codes[0].shape[0])],
            "max_dim": max_dim,
            "exposure_times_s": [round(float(value), 6) for value in bracket.times],
            "exposure_source": bracket.sources[0] if bracket.sources else "unknown",
            "radiance_log_rmse_stops": round(error["log_rmse"], 4),
            "radiance_log_bias_stops": round(error.get("log_bias", float("nan")), 4),
            "display_psnr_db": round(psnr(reference_display, display), 3),
            "clipped_high": round(clipping_fractions(display)["clipped_high"], 4),
            "clipped_low": round(clipping_fractions(display)["clipped_low"], 4),
            "reference_clipped_high": round(clipping_fractions(reference_display)["clipped_high"], 4),
            "reference_clipped_low": round(clipping_fractions(reference_display)["clipped_low"], 4),
            "mid_frame_clipped_high": round(clipping_fractions(mid)["clipped_high"], 4),
            "mid_frame_clipped_low": round(clipping_fractions(mid)["clipped_low"], 4),
            "radiance_range_stops": round(range_in_stops(luminance(radiance)), 3),
            "reference_radiance_range_stops": round(range_in_stops(luminance(reference_radiance)), 3),
            "fallback_fraction": round(merge.fallback_fraction, 5),
            "reference_fallback_fraction": round(reference_merge.fallback_fraction, 5),
            "tonemap": params,
        }
    )
    return record, display, reference_display, ghosted_codes[len(ghosted_codes) // 2]


def summarise(records: list) -> dict:
    """Aggregate per-scene records into one summary block."""
    done = [record for record in records if record["success"]]

    def _mean(values):
        return float(np.mean(values)) if values else float("nan")

    def _std(values):
        return float(np.std(values)) if values else float("nan")

    return {
        "scenes": len(records),
        "measured": len(done),
        "radiance_log_rmse_stops_mean": round(_mean([record["radiance_log_rmse_stops"] for record in done]), 4),
        "radiance_log_rmse_stops_std": round(_std([record["radiance_log_rmse_stops"] for record in done]), 4),
        "display_psnr_db_mean": round(_mean([record["display_psnr_db"] for record in done]), 3),
        "display_psnr_db_std": round(_std([record["display_psnr_db"] for record in done]), 3),
        "clipped_high_mean": round(_mean([record["clipped_high"] for record in done]), 4),
        "clipped_low_mean": round(_mean([record["clipped_low"] for record in done]), 4),
        "reference_clipped_high_mean": round(_mean([record["reference_clipped_high"] for record in done]), 4),
        "mid_frame_clipped_high_mean": round(_mean([record["mid_frame_clipped_high"] for record in done]), 4),
        "radiance_range_stops_mean": round(_mean([record["radiance_range_stops"] for record in done]), 3),
        "seconds_mean": round(_mean([record.get("seconds", 0.0) for record in records]), 3),
        "failures": [
            {"scene": record["scene"], "error": record.get("error", "")}
            for record in records
            if not record["success"]
        ],
    }


def write_figures(figures: list, output_dir: Path) -> list:
    """Write one side-by-side JPEG per exported scene."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, mid, display, reference_display in figures:
        panels = [
            cv2.resize(image, (display.shape[1], display.shape[0]), interpolation=cv2.INTER_AREA)
            if image.shape[:2] != display.shape[:2]
            else image
            for image in (mid, display, reference_display)
        ]
        combined = np.concatenate([panel[:, :, ::-1] for panel in panels], axis=1)
        slug = name.replace("/", "_").replace("setup", "").strip("_")
        path = output_dir / f"{slug}_comparison.jpg"
        cv2.imwrite(str(path), combined, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        written.append(str(path.relative_to(PROJECT_ROOT)))
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cambridge deghosting dataset evaluation for the HDR fusion.")
    parser.add_argument("--data-root", type=Path, required=True, help="folder holding the extracted JPEG stacks")
    parser.add_argument("--method", default="reinhard", choices=["reinhard", "log", "linear"])
    parser.add_argument(
        "--max-dim",
        type=int,
        default=900,
        help="downscale every frame to this longest side before fusing; 0 keeps the camera resolution (default: 900)",
    )
    parser.add_argument("--limit", type=int, default=0, help="evaluate at most this many scenes (0 = all)")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "results" / "cambridge.json",
        help="where to write the JSON report",
    )
    parser.add_argument("--figures", type=int, default=1, help="write a comparison figure for this many scenes")
    parser.add_argument("--quiet", action="store_true", help="suppress per-scene progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    scenes = find_scenes(arguments.data_root)
    if arguments.limit:
        scenes = scenes[: arguments.limit]
    if not scenes:
        print(f"no scene with a ghosted and a reference JPEG stack under {arguments.data_root}", file=sys.stderr)
        return 2

    records = []
    figures = []
    for index, scene in enumerate(scenes):
        try:
            record, display, reference_display, mid = evaluate_scene(scene, arguments.method, arguments.max_dim)
        except Exception as error:  # noqa: BLE001 - one bad scene must not stop the run
            records.append({"scene": scene["name"], "success": False, "error": f"{type(error).__name__}: {error}"})
            if not arguments.quiet:
                print(f"{scene['name']}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        records.append(record)
        if index < arguments.figures:
            figures.append((scene["name"], mid, display, reference_display))
        if not arguments.quiet:
            print(
                f"{scene['name']}: radiance {record['radiance_log_rmse_stops']:.3f} stops, "
                f"display PSNR {record['display_psnr_db']:.2f} dB, "
                f"high clipping {record['clipped_high'] * 100:.2f}% vs "
                f"{record['reference_clipped_high'] * 100:.2f}% reference",
                flush=True,
            )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]),
        "dataset": DATASET,
        "method": arguments.method,
        "max_dim": arguments.max_dim,
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "summary": summarise(records),
        "scenes": records,
    }
    if figures:
        payload["figures"] = write_figures(figures, PROJECT_ROOT / "docs" / "results" / "cambridge")

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = payload["summary"]
    print()
    print(
        f"{summary['measured']}/{summary['scenes']} scenes: radiance {summary['radiance_log_rmse_stops_mean']:.3f} "
        f"+/- {summary['radiance_log_rmse_stops_std']:.3f} stops, display PSNR "
        f"{summary['display_psnr_db_mean']:.2f} +/- {summary['display_psnr_db_std']:.2f} dB"
    )
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
