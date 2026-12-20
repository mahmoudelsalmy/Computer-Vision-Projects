"""Download and inspect the Kaggle highway traffic dataset.

The dataset is the UCSD traffic database (I-5, 188th St, Seattle, 5-6 August
2004) published on Kaggle as ``aryashah2k/highway-traffic-videos-dataset``. It
is downloaded with the public HTTP API, which needs no credentials.

The data is not committed to the repository. This script is the only supported
way to obtain it, and it prints what the archive actually contains so the
numbers in the README can be checked.

Usage::

    python scripts/fetch_dataset.py --dest data/input/highway_traffic
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import cv2

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "aryashah2k/highway-traffic-videos-dataset"
)
ARCHIVE_NAME = "highway-traffic-videos-dataset.zip"


def download(url: str, target: Path) -> Path:
    """Download ``url`` to ``target`` unless it is already there."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"archive already present: {target} ({target.stat().st_size} bytes)")
        return target
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as handle:
        handle.write(response.read())
    print(f"saved {target} ({target.stat().st_size} bytes)")
    return target


def extract(archive: Path, dest: Path) -> Path:
    """Extract the archive once and return the directory holding ``video/``."""
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "video"
    if marker.is_dir() and any(marker.iterdir()):
        print(f"dataset already extracted in {dest}")
        return dest
    print(f"extracting {archive} -> {dest}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    return dest


def read_info(root: Path) -> Dict[str, Dict[str, str]]:
    """Parse ``info.txt`` (one row per clip) if the archive ships one."""
    info_path = root / "info.txt"
    rows: Dict[str, Dict[str, str]] = {}
    if not info_path.exists():
        return rows
    for line in info_path.read_text(errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 9:
            parts = line.split()
        if len(parts) < 9:
            continue
        rows[parts[0]] = {
            "date": parts[1],
            "timestamp": parts[2],
            "direction": parts[3],
            "day_night": parts[4],
            "weather": parts[5],
            "start_frame": parts[6],
            "frames": parts[7],
            "traffic_class": parts[8],
        }
    return rows


def probe_videos(video_dir: Path) -> List[Dict[str, object]]:
    """Read the resolution, frame rate and frame count of every clip."""
    clips: List[Dict[str, object]] = []
    for path in sorted(video_dir.glob("*.avi")):
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            clips.append({"name": path.stem, "error": "cannot open"})
            capture.release()
            continue
        clips.append(
            {
                "name": path.stem,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(float(capture.get(cv2.CAP_PROP_FPS)), 2),
                "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                "bytes": path.stat().st_size,
            }
        )
        capture.release()
    return clips


def summarize(root: Path) -> Dict[str, object]:
    """Build the dataset description written to ``docs/results``."""
    video_dir = root / "video"
    clips = probe_videos(video_dir)
    info = read_info(root)
    sizes = {(c.get("width"), c.get("height")) for c in clips if "width" in c}
    fps_values = sorted({c.get("fps") for c in clips if "fps" in c})
    frame_counts = [int(c["frames"]) for c in clips if "frames" in c]
    classes: Dict[str, int] = {}
    for row in info.values():
        classes[row["traffic_class"]] = classes.get(row["traffic_class"], 0) + 1
    weather: Dict[str, int] = {}
    for row in info.values():
        weather[row["weather"]] = weather.get(row["weather"], 0) + 1
    extra = sorted(
        p.name for p in root.iterdir() if p.is_file() and p.name != "info.txt"
    )
    return {
        "source": "Kaggle aryashah2k/highway-traffic-videos-dataset (UCSD traffic database)",
        "location": "I-5 southbound, 188th St, Seattle, WA, USA",
        "capture_date": "2004-08-05 to 2004-08-06",
        "clip_count": len(clips),
        "resolutions": sorted([list(s) for s in sizes]),
        "fps_values": fps_values,
        "frames_min": min(frame_counts) if frame_counts else None,
        "frames_max": max(frame_counts) if frame_counts else None,
        "frames_mean": round(sum(frame_counts) / len(frame_counts), 1) if frame_counts else None,
        "duration_s_mean": round(
            (sum(frame_counts) / len(frame_counts)) / (fps_values[0] or 1), 2
        ) if frame_counts and fps_values else None,
        "traffic_class_counts": classes,
        "weather_counts": weather,
        "total_bytes": sum(int(c.get("bytes", 0)) for c in clips),
        "other_files": extra,
        "vehicle_annotations": False,
        "annotation_note": (
            "The archive ships per-clip traffic-state labels (light/medium/heavy) "
            "in info.txt. It contains no per-vehicle bounding boxes, tracks or "
            "vehicle-type labels, and traffic_patches.mat holds 48x48 road-texture "
            "patches rather than vehicle crops. Counting and classification "
            "ground truth therefore had to be annotated by hand (see "
            "data/annotations/)."
        ),
        "clip_sample": clips[:3],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/input/highway_traffic",
                        help="where the dataset is extracted")
    parser.add_argument("--summary", default="docs/results/dataset_summary.json",
                        help="where to write the dataset description")
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    archive = download(DATASET_URL, dest.parent / ARCHIVE_NAME)
    root = extract(archive, dest)
    summary = summarize(root)
    if not summary["clip_count"]:
        print("error: no clips found after extraction", file=sys.stderr)
        return 1
    out = Path(args.summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"clips            : {summary['clip_count']}")
    print(f"resolutions      : {summary['resolutions']}")
    print(f"fps              : {summary['fps_values']}")
    print(f"frames per clip  : {summary['frames_min']}-{summary['frames_max']}")
    print(f"duration (mean)  : {summary['duration_s_mean']} s")
    print(f"traffic classes  : {summary['traffic_class_counts']}")
    print(f"vehicle labels   : none (traffic-state labels only)")
    print(f"summary written  : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
