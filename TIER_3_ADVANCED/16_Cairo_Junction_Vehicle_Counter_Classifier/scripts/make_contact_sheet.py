"""Build labelled contact sheets of vehicle crops for hand labelling.

The crops come from :mod:`scripts.extract_crops`. Cells are numbered so that a
human can write ``index,label`` rows into ``data/annotations/crop_labels.csv``
without typing file names.

Usage::

    python scripts/make_contact_sheet.py --index data/crops/index.csv \
        --out data/crops/sheets --sample 200 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

CELL_W = 132
CELL_H = 132
COLS = 6
ROWS = 4
PER_SHEET = COLS * ROWS


def load_index(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def filter_rows(rows: List[Dict[str, str]], args: argparse.Namespace) -> List[Dict[str, str]]:
    """Keep boxes that look like a single vehicle near the camera."""
    kept = []
    for row in rows:
        w, h = float(row["w"]), float(row["h"])
        aspect = w / h if h else 0.0
        if w < args.min_w or w > args.max_w or h < args.min_h or h > args.max_h:
            continue
        if aspect < args.min_aspect or aspect > args.max_aspect:
            continue
        if float(row["area"]) < max(args.min_area, args.min_index_area):
            continue
        kept.append(row)
    return kept


def sample_rows(rows: List[Dict[str, str]], count: int, seed: int) -> List[Dict[str, str]]:
    """Sample ``count`` rows, keeping the clip mix balanced."""
    by_clip: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        by_clip.setdefault(row["clip"], []).append(row)
    rng = random.Random(seed)
    clips = sorted(by_clip)
    rng.shuffle(clips)
    picked: List[Dict[str, str]] = []
    index = 0
    while len(picked) < count and clips:
        clip = clips[index % len(clips)]
        bucket = by_clip[clip]
        if bucket:
            picked.append(bucket.pop(rng.randrange(len(bucket))))
        else:
            clips.remove(clip)
            continue
        index += 1
    return picked


def build_sheet(items: List[Dict[str, str]], crop_dir: Path, out_path: Path, start: int) -> None:
    sheet = np.full((ROWS * CELL_H, COLS * CELL_W, 3), 245, np.uint8)
    for position, row in enumerate(items):
        crop_path = crop_dir / f"{row['crop_id']}.png"
        crop = cv2.imread(str(crop_path))
        if crop is None:
            continue
        scale = min((CELL_W - 12) / crop.shape[1], (CELL_H - 34) / crop.shape[0])
        resized = cv2.resize(
            crop,
            (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        r, c = divmod(position, COLS)
        x0 = c * CELL_W + (CELL_W - resized.shape[1]) // 2
        y0 = r * CELL_H + 22
        sheet[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
        cv2.rectangle(sheet, (c * CELL_W, r * CELL_H),
                      (c * CELL_W + CELL_W - 1, r * CELL_H + CELL_H - 1), (200, 200, 200), 1)
        cv2.putText(sheet, f"{start + position}", (c * CELL_W + 5, r * CELL_H + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        caption = f"{row['w']}x{row['h']}"
        cv2.putText(sheet, caption, (c * CELL_W + 5, r * CELL_H + CELL_H - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 90, 90), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="data/crops/index.csv")
    parser.add_argument("--crop-dir", default="data/crops")
    parser.add_argument("--out", default="data/crops/sheets")
    parser.add_argument("--sample", type=int, default=0, help="label only N crops (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--key", default="data/crops/label_key.csv")
    parser.add_argument("--min-w", type=float, default=18.0)
    parser.add_argument("--max-w", type=float, default=70.0)
    parser.add_argument("--min-h", type=float, default=12.0)
    parser.add_argument("--max-h", type=float, default=60.0)
    parser.add_argument("--min-aspect", type=float, default=0.7)
    parser.add_argument("--max-aspect", type=float, default=2.8)
    parser.add_argument("--min-area", type=float, default=220.0)
    parser.add_argument("--start-index", type=int, default=1,
                        help="number of the first cell, so sheets can continue a labelling run")
    parser.add_argument("--min-index-area", type=float, default=0.0,
                        help="optional: only keep crops at least this large")
    args = parser.parse_args(argv)

    rows = filter_rows(load_index(Path(args.index)), args)
    print(f"{len(rows)} crops pass the size filter")
    if args.sample:
        rows = sample_rows(rows, args.sample, args.seed)
    rows.sort(key=lambda r: (r["clip"], int(r["track_id"])))

    out_dir = Path(args.out)
    crop_dir = Path(args.crop_dir)
    sheets = 0
    for start in range(0, len(rows), PER_SHEET):
        chunk = rows[start:start + PER_SHEET]
        build_sheet(chunk, crop_dir, out_dir / f"sheet_{sheets + 1:02d}.png",
                    args.start_index + start)
        sheets += 1

    key_path = Path(args.key)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with open(key_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "crop_id", "clip", "track_id", "frame",
                         "x", "y", "w", "h", "area", "crossed"])
        for position, row in enumerate(rows, start=args.start_index):
            writer.writerow([position, row["crop_id"], row["clip"], row["track_id"],
                             row["frame"], row["x"], row["y"], row["w"], row["h"],
                             row["area"], row["crossed"]])
    print(f"{len(rows)} crops in {sheets} sheets -> {out_dir}")
    print(f"label key -> {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
