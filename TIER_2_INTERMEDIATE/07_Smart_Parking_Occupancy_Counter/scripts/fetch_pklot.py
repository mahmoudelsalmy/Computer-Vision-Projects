"""Download a small labelled subset of the PKLot parking-lot database.

The full PKLot release is about 4.9 GB. This script pulls a modest, fixed
subset instead: a handful of camera-days from a mirror of PKLot that ships the
full 1280x720 frames with per-space annotations, enough for calibration and a
held-out evaluation.

Source: https://huggingface.co/datasets/dronefreak/PKLot, an unofficial
redistribution of PKLot in YOLO layout (CC BY 4.0). Original database:
https://web.inf.ufpr.br/vri/databases/parking-lot-database/

Usage (from the project directory):

    python scripts/fetch_pklot.py                 # default subset, ~40 MB
    python scripts/fetch_pklot.py --list          # show the configured sequences
    python scripts/fetch_pklot.py --only pucpr_2012-09-20_sunny

Files land in ``data/input/pklot/<sequence>/``: the JPEG frames plus an
``annotations.json`` with the per-frame space boxes and labels. Nothing is
committed; ``data/input/`` is ignored by git.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATASET = "dronefreak/PKLot"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/images"
OUTPUT_DIR = Path("data/input/pklot")


@dataclass(frozen=True)
class SequenceSpec:
    name: str
    split: str
    prefix: str
    camera: str
    weather: str
    role: str
    frames: int


SEQUENCES: tuple[SequenceSpec, ...] = (
    SequenceSpec("pucpr_2012-09-17_sunny", "train", "PUCPR_2012-09-17", "PUCPR", "sunny", "calibration", 40),
    SequenceSpec("pucpr_2012-09-20_sunny", "test", "PUCPR_2012-09-20", "PUCPR", "sunny", "evaluation", 40),
    SequenceSpec("pucpr_2012-10-29_sunny", "test", "PUCPR_2012-10-29", "PUCPR", "sunny", "evaluation", 40),
    SequenceSpec("ufpr04_2013-01-17_sunny", "test", "UFPR04_2013-01-17", "UFPR04", "sunny", "evaluation", 40),
    SequenceSpec("ufpr04_2013-01-20_cloudy", "test", "UFPR04_2013-01-20", "UFPR04", "cloudy", "evaluation", 40),
    SequenceSpec("ufpr04_2013-01-21_sunny", "test", "UFPR04_2013-01-21", "UFPR04", "sunny", "evaluation", 40),
    SequenceSpec("ufpr05_2013-03-12_cloudy", "test", "UFPR05_2013-03-12", "UFPR05", "cloudy", "evaluation", 40),
    SequenceSpec("ufpr05_2013-04-14_sunny", "test", "UFPR05_2013-04-14", "UFPR05", "sunny", "evaluation", 40),
    # Geometry-only camera-days: never evaluated, used to fix the bay polygons on
    # frames that take no part in any reported result.
    SequenceSpec("pucpr_2012-09-12_sunny", "train", "PUCPR_2012-09-12", "PUCPR", "sunny", "geometry", 12),
    SequenceSpec("ufpr04_2013-01-16_sunny", "train", "UFPR04_2013-01-16", "UFPR04", "sunny", "geometry", 12),
    SequenceSpec("ufpr05_2013-03-05_cloudy", "train", "UFPR05_2013-03-05", "UFPR05", "cloudy", "geometry", 12),
)


def fetch_bytes(url: str, attempts: int = 3) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            last_error = exc
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def load_metadata(split: str, cache_dir: Path) -> list[dict]:
    cache = cache_dir / f"metadata_{split}.jsonl"
    if cache.exists():
        text = cache.read_text(encoding="utf-8")
    else:  # pragma: no cover - network
        cache.parent.mkdir(parents=True, exist_ok=True)
        text = fetch_bytes(f"{BASE_URL}/{split}/metadata.jsonl").decode("utf-8")
        cache.write_text(text, encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def select_evenly(entries: list[dict], count: int) -> list[dict]:
    if count >= len(entries):
        return entries
    step = (len(entries) - 1) / (count - 1)
    picked = []
    seen = set()
    for index in range(count):
        position = round(index * step)
        if position in seen:
            continue
        seen.add(position)
        picked.append(entries[position])
    return picked


def download_sequence(spec: SequenceSpec, cache_dir: Path, overwrite: bool = False) -> dict:
    target = OUTPUT_DIR / spec.name
    frames_dir = target / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    entries = [row for row in load_metadata(spec.split, cache_dir)
               if row["file_name"].startswith(spec.prefix + "_")]
    entries.sort(key=lambda row: row["file_name"])
    if not entries:
        raise SystemExit(f"no frames found for prefix {spec.prefix!r} in split {spec.split!r}")
    selected = select_evenly(entries, spec.frames)

    frames = []
    for index, row in enumerate(selected, start=1):
        file_name = row["file_name"]
        local = frames_dir / file_name
        if overwrite or not local.exists():
            payload = fetch_bytes(f"{BASE_URL}/{spec.split}/{file_name}")
            local.write_bytes(payload)
        date = spec.prefix.split("_")[1]
        stamp = file_name[len(spec.prefix) + 1:-4].replace("_", ":")
        frames.append({
            "file_name": file_name,
            "timestamp": f"{date}T{stamp}",
            "boxes": row["objects"]["bbox"],
            "categories": row["objects"]["category"],
        })
        print(f"  [{index}/{len(selected)}] {file_name}", flush=True)

    annotations = {
        "sequence": spec.name,
        "camera": spec.camera,
        "weather": spec.weather,
        "role": spec.role,
        "split": spec.split,
        "source": f"https://huggingface.co/datasets/{DATASET}",
        "frames": frames,
    }
    (target / "annotations.json").write_text(json.dumps(annotations, indent=2) + "\n",
                                             encoding="utf-8")
    return {"sequence": spec.name, "frames": len(frames), "path": str(target)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", default=None,
                        help="download only these sequence names (repeatable)")
    parser.add_argument("--list", action="store_true", help="list configured sequences and exit")
    parser.add_argument("--overwrite", action="store_true", help="re-download existing frames")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/input/.cache"),
                        help="where to keep the split metadata files")
    args = parser.parse_args(argv)

    if args.list:
        for spec in SEQUENCES:
            print(f"{spec.name:32s} split={spec.split:5s} weather={spec.weather:7s} "
                  f"role={spec.role:12s} frames={spec.frames}")
        return 0

    specs = [spec for spec in SEQUENCES if not args.only or spec.name in args.only]
    if not specs:
        print(f"error: no configured sequence matches {args.only}", file=sys.stderr)
        return 2

    total = 0
    for spec in specs:
        print(f"{spec.name} ({spec.camera}, {spec.weather}, {spec.split})")
        info = download_sequence(spec, args.cache_dir, overwrite=args.overwrite)
        total += info["frames"]
        print(f"  -> {info['frames']} frames in {info['path']}")
    print(f"downloaded {total} frames from {len(specs)} sequences into {OUTPUT_DIR}")
    print("PKLot is CC BY 4.0; cite Almeida et al. (2015) when using it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
