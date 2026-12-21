"""Render the figures used by the README.

Two figures, both derived from the BMD-45 subset:

* ``bmd45_annotated_frame.png`` - a real validation frame with the dataset's own
  box annotations and the pipeline's three class groups, so the reader can see
  what the boxes actually look like. The frame is pixelated before the boxes are
  drawn: BMD-45 is operational CCTV and the source frame shows pedestrians and
  readable number plates.
* ``clip_crossing.png`` - one frame of a reconstructed clip with the pipeline's
  live tracks, the counting line and the running count drawn on it.

Usage::

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import bmd45  # noqa: E402
from vehicle_counter.detector import DetectorConfig  # noqa: E402
from vehicle_counter.pipeline import PipelineConfig, VideoProcessor  # noqa: E402

OUT_DIR = PROJECT_ROOT / "docs" / "results" / "bmd45"
ROOT = PROJECT_ROOT / "data" / "input" / "bmd45"

COLOURS: Dict[str, tuple] = {
    "car": (90, 220, 90),
    "bus_truck": (60, 170, 255),
    "motorcycle": (255, 120, 255),
    "other": (200, 200, 200),
}

# BMD-45 is operational CCTV: a frame shows pedestrians and readable number
# plates. The published figure keeps the box geometry and the class groups but
# not the photographic detail, so the frame is pixelated before the boxes are
# drawn. Anyone re-rendering the figure gets the same treatment.
PIXEL_BLOCK = 14


def pixelate(image, block: int = PIXEL_BLOCK):
    """Downscale then upscale with nearest neighbours, destroying fine detail."""
    height, width = image.shape[:2]
    small = cv2.resize(
        image,
        (max(1, width // block), max(1, height // block)),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def annotated_frame() -> Path:
    paths = bmd45.subset_paths(ROOT)
    manifest = bmd45.load_manifest(ROOT)
    if manifest is None:
        raise SystemExit("subset manifest missing; run scripts/fetch_bmd45.py")
    coco = bmd45.load_coco(paths["coco"])
    grouped = bmd45.boxes_by_image(coco)

    # Pick the frame in the subset with the most boxes: it shows the taxonomy.
    entry = max(manifest["images"], key=lambda item: item["boxes"])
    image = cv2.imread(str(paths["images"] / entry["local_file"]))
    scale = 960.0 / image.shape[1]
    image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    image = pixelate(image)

    for box in grouped.get(int(entry["id"]), []):
        group = bmd45.CLASS_GROUPS.get(str(box["category"]), "other")
        colour = COLOURS.get(group, COLOURS["other"])
        x = int(box["x"] * scale)
        y = int(box["y"] * scale)
        w = int(box["w"] * scale)
        h = int(box["h"] * scale)
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(
            image,
            f"{box['category']} -> {group}",
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colour,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        f"BMD-45 {entry['file_name']} - {len(grouped.get(int(entry['id']), []))} annotated boxes",
        (10, image.shape[0] - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "photograph pixelated so no pedestrian or number plate is readable",
        (10, image.shape[0] - 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    x = 10
    for group, colour in COLOURS.items():
        cv2.rectangle(image, (x, image.shape[0] - 13), (x + 16, image.shape[0] - 5), colour, -1)
        cv2.putText(image, group, (x + 22, image.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, colour, 1, cv2.LINE_AA)
        x += 30 + 9 * len(group)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "bmd45_annotated_frame.png"
    cv2.imwrite(str(target), image)
    return target


def crossing_frame() -> Path:
    ground_truth = json.loads(
        (PROJECT_ROOT / "data" / "annotations" / "bmd45_clips.json").read_text(encoding="utf-8")
    )
    clip = ground_truth["clips"][0]
    stills = OUT_DIR / "clip_stills"
    config = PipelineConfig(
        draw=True,
        direction="up",
        line_fraction=float(clip["line_fraction"]),
        detector=DetectorConfig(),
    )
    VideoProcessor(config).process(
        str(ROOT / "clips" / clip["file"]),
        stills_dir=str(stills),
        still_frames=[clip["crossing_frames"][-2]],
    )
    produced = sorted(stills.glob("frame_*.png"))
    if not produced:
        raise SystemExit("no still written")
    target = OUT_DIR / "clip_crossing.png"
    cv2.imwrite(str(target), cv2.imread(str(produced[0])))
    return target


def main() -> int:
    print(annotated_frame())
    print(crossing_frame())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
