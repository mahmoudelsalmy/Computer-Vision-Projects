"""Download the bounded BMD-45 subset this project is evaluated on.

BMD-45 is a 1920x1080 CCTV vehicle-detection benchmark (45,986 frames from
3,679 cameras in Bengaluru). The whole dataset is tens of gigabytes and is
never committed: this script downloads the validation annotations plus a fixed
subset of frames and writes a manifest describing exactly what was fetched.

* Dataset: https://huggingface.co/datasets/weizhiweide1/BMD-45
* Licence: CC BY 4.0 (see ``scripts/bmd45.py`` for the full attribution)

Everything is deterministic: the same command downloads the same frames.

Usage::

    python scripts/fetch_bmd45.py --dest data/input/bmd45 --frames 48
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import bmd45  # noqa: E402


def fetch(dest: Path, frames: int, force: bool) -> dict:
    paths = bmd45.subset_paths(dest)
    annotations_path = bmd45.download(
        bmd45.raw_url(f"{bmd45.SPLIT}/_annotations.coco.json"),
        paths["coco"],
        force=force,
    )
    coco = bmd45.load_coco(annotations_path)
    subset = bmd45.select_subset(coco, frames)

    for frame in subset:
        bmd45.download(
            bmd45.raw_url(f"{bmd45.SPLIT}/{frame['file_name']}"),
            paths["images"] / frame["file_name"].split("/")[-1],
            force=force,
        )

    manifest = {
        "dataset": bmd45.REPO_ID,
        "dataset_url": bmd45.DATASET_URL,
        "licence": bmd45.LICENCE,
        "licence_url": bmd45.LICENCE_URL,
        "attribution": bmd45.ATTRIBUTION,
        "citation": bmd45.CITATION,
        "split": bmd45.SPLIT,
        "retrieved": date.today().isoformat(),
        "frames": frames,
        "selection": "sorted by image id, even stride, 3-22 boxes per frame",
        "images": [
            {
                "id": frame["id"],
                "file_name": frame["file_name"],
                "local_file": frame["file_name"].split("/")[-1],
                "boxes": len(frame["boxes"]),
            }
            for frame in subset
        ],
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "subset": subset}


def write_summary(dest: Path, result: dict) -> Path:
    manifest = result["manifest"]
    subset = result["subset"]
    grouped = bmd45.class_histogram(subset)
    summary = {
        "dataset": manifest["dataset"],
        "dataset_url": manifest["dataset_url"],
        "licence": manifest["licence"],
        "attribution": manifest["attribution"],
        "retrieved": manifest["retrieved"],
        "split": manifest["split"],
        "frames_downloaded": len(subset),
        "image_size": {"width": bmd45.RESOLUTION[0], "height": bmd45.RESOLUTION[1]},
        "boxes_in_subset": sum(len(frame["boxes"]) for frame in subset),
        "boxes_per_frame": {
            "min": min(len(frame["boxes"]) for frame in subset),
            "max": max(len(frame["boxes"]) for frame in subset),
            "mean": round(
                sum(len(frame["boxes"]) for frame in subset) / float(len(subset)), 2
            ),
        },
        "classes_in_subset": grouped,
        "pipeline_class_groups": {
            group: sum(
                count
                for name, count in grouped.items()
                if bmd45.CLASS_GROUPS.get(name) == group
            )
            for group in ("car", "bus_truck", "motorcycle", "other")
        },
        "notes": [
            "BMD-45 frames are single stills sampled from long recordings; the "
            "dataset has no temporal sequences, so counting is measured on clips "
            "reconstructed from these frames (see scripts/build_clips.py).",
            "The dataset archive is not committed: data/input/ is ignored.",
        ],
    }
    out = PROJECT_ROOT / "docs" / "results" / "dataset_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(PROJECT_ROOT / "data" / "input" / "bmd45"))
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    result = fetch(Path(args.dest), args.frames, args.force)
    summary_path = write_summary(Path(args.dest), result)
    manifest = result["manifest"]
    print(f"downloaded {len(result['subset'])} frames from {manifest['split']}")
    print(f"licence: {manifest['licence']} ({manifest['licence_url']})")
    print(f"manifest: {bmd45.subset_paths(Path(args.dest))['manifest']}")
    print(f"summary:  {summary_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
