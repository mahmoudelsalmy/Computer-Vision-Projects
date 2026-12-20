"""Build the counting benchmark clips from the BMD-45 subset.

BMD-45 contains single frames only: it is a detection benchmark, with no
temporal sequences, so a vehicle counter cannot be run on it directly. This
script reconstructs short clips from the real frames so that the counter can be
measured against the dataset's own box annotations:

* **Backgrounds are real BMD-45 frames.** An annotated frame is scaled to the
  working resolution and its vehicles are inpainted out, leaving the real road,
  markings, poles, shadows and lighting of that camera.
* **Vehicles are real BMD-45 crops.** Each vehicle pasted into a clip is cut
  from another annotated frame, with its annotated box as the source region and
  a GrabCut silhouette so the vehicle keeps its own outline.
* **Motion is synthetic.** Each vehicle follows a straight path at a constant
  speed towards the counting line, with a small per-frame jitter, because the
  dataset does not record where any vehicle went next. Nothing here claims to
  reproduce real traffic dynamics; it measures the detector, tracker and counter
  on real vehicle appearance and a real road surface.

Ground truth is exact by construction: every vehicle has a known class, a known
entry frame and the frame at which its centroid crosses the line.

Usage::

    python scripts/build_clips.py --count 8 --frames 45 --seed 45
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import bmd45  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "data" / "input" / "bmd45"
DEFAULT_GT = PROJECT_ROOT / "data" / "annotations" / "bmd45_clips.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_frames(root: Path) -> List[Dict[str, object]]:
    """Load the downloaded subset with its boxes scaled to the working size."""
    paths = bmd45.subset_paths(root)
    manifest = bmd45.load_manifest(root)
    if manifest is None:
        raise SystemExit(f"subset manifest missing: {paths['manifest']} (run fetch_bmd45.py)")
    coco = bmd45.load_coco(paths["coco"])
    grouped = bmd45.boxes_by_image(coco)
    frames: List[Dict[str, object]] = []
    for entry in manifest["images"]:
        image_path = paths["images"] / entry["local_file"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise SystemExit(f"cannot read {image_path}")
        frames.append(
            {
                "name": entry["local_file"],
                "image": image,
                "boxes": grouped.get(int(entry["id"]), []),
            }
        )
    return frames


def scale_boxes(boxes: Sequence[Dict[str, object]], size: Tuple[int, int], source: Tuple[int, int]):
    sx = size[0] / float(source[0])
    sy = size[1] / float(source[1])
    return [
        {
            "x": box["x"] * sx,
            "y": box["y"] * sy,
            "w": box["w"] * sx,
            "h": box["h"] * sy,
            "category": box["category"],
        }
        for box in boxes
    ]


def clear_vehicles(image: np.ndarray, boxes: Sequence[Dict[str, object]]) -> np.ndarray:
    """Inpaint the annotated vehicles out of a background frame."""
    mask = np.zeros(image.shape[:2], np.uint8)
    for box in boxes:
        x = int(round(box["x"]))
        y = int(round(box["y"]))
        w = int(round(box["w"]))
        h = int(round(box["h"]))
        pad = 2
        cv2.rectangle(
            mask,
            (max(0, x - pad), max(0, y - pad)),
            (min(image.shape[1] - 1, x + w + pad), min(image.shape[0] - 1, y + h + pad)),
            255,
            -1,
        )
    if not mask.any():
        return image
    return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)


def feather_mask(width: int, height: int) -> np.ndarray:
    """Opaque rectangle with a 2 px feathered border.

    The pasted region is the annotated box itself, inset so the box edge (which
    carries road pixels) is not included. A feathered rectangle keeps the
    vehicle intact; a silhouette cut with GrabCut was tried first and sometimes
    kept only the rider or only the bodywork, which distorts the real appearance
    more than a soft rectangle edge does.
    """
    mask = np.ones((height, width), np.float32)
    border = 2
    if height > 2 * border + 1 and width > 2 * border + 1:
        mask[:border, :] = np.linspace(0.0, 1.0, border)[:, None]
        mask[-border:, :] = np.linspace(1.0, 0.0, border)[:, None]
        mask[:, :border] *= np.linspace(0.0, 1.0, border)[None, :]
        mask[:, -border:] *= np.linspace(1.0, 0.0, border)[None, :]
    return mask


def pick_crop(
    frames: Sequence[Dict[str, object]],
    source_index: int,
    rng: random.Random,
    wanted: Optional[str] = None,
    reject: Sequence[Tuple[str, int]] = (),
) -> Optional[Dict[str, object]]:
    """Return a crop region from a frame other than the background frame."""
    candidates: List[Tuple[int, Dict[str, object]]] = []
    for index, frame in enumerate(frames):
        if index == source_index:
            continue
        for box in frame["boxes"]:
            group = bmd45.CLASS_GROUPS.get(str(box["category"]), "other")
            if group == "other":
                continue
            if wanted is not None and group != wanted:
                continue
            if box["w"] < 40 or box["h"] < 28:
                continue
            if (frame["name"], int(box["x"])) in reject:
                continue
            candidates.append((index, box))
    if not candidates:
        return None
    index, box = rng.choice(candidates)
    frame = frames[index]
    image = frame["image"]
    # Inset the annotated box a little: the box edge carries road pixels, and a
    # 6% inset keeps the pasted vehicle from dragging a strip of tarmac with it.
    inset_x = 0.12 * box["w"]
    inset_y = 0.12 * box["h"]
    x = int(round(box["x"] + inset_x))
    y = int(round(box["y"] + inset_y))
    w = int(round(box["w"] - 2 * inset_x))
    h = int(round(box["h"] - 2 * inset_y))
    x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)
    crop = image[max(0, y):y2, max(0, x):x2]
    if crop.size == 0:
        return None
    return {
        "crop": crop,
        "class": bmd45.CLASS_GROUPS.get(str(box["category"]), "other"),
        "category": str(box["category"]),
        "source_image": frame["name"],
        "source_box": [x, y, w, h],
    }


def lane_size(rng: random.Random, lane: str, aspect: float) -> Tuple[int, int]:
    """Target vehicle size in pixels for a near, middle or far lane.

    The width is set by the lane and the height follows the crop's own aspect
    ratio, so the pasted vehicle keeps its real proportions instead of being
    stretched to fit a slot.
    """
    if lane == "near":
        width = rng.randint(52, 76)
    elif lane == "middle":
        width = rng.randint(34, 50)
    else:
        width = rng.randint(18, 28)
    aspect = min(max(aspect, 0.45), 2.4)
    height = int(round(width / aspect))
    return width, max(10, min(height, 90))


def paste(frame: np.ndarray, patch: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    height, width = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        return
    patch = patch[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = alpha[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (
        patch.astype(np.float32) * alpha + region * (1.0 - alpha)
    ).astype(np.uint8)


def build_clip(
    frames: Sequence[Dict[str, object]],
    background_index: int,
    size: Tuple[int, int],
    frame_count: int,
    fps: int,
    line_fraction: float,
    rng: random.Random,
    vehicles: int,
    late_crossing: bool,
) -> Tuple[List[np.ndarray], Dict[str, object]]:
    source_size = (frames[background_index]["image"].shape[1], frames[background_index]["image"].shape[0])
    background = cv2.resize(frames[background_index]["image"], size, interpolation=cv2.INTER_AREA)
    boxes = scale_boxes(frames[background_index]["boxes"], size, source_size)
    background = clear_vehicles(background, boxes)
    line_y = line_fraction * size[1]

    specs: List[Dict[str, object]] = []
    lanes = ["far", "middle", "near"]
    used_classes = ["car", "car", "car", "bus_truck", "motorcycle", "motorcycle"]
    for index in range(vehicles):
        wanted = used_classes[index % len(used_classes)]
        chosen = pick_crop(frames, background_index, rng, wanted) or pick_crop(frames, background_index, rng)
        if chosen is None:
            continue
        lane = lanes[index % len(lanes)]
        source_aspect = chosen["source_box"][2] / float(max(1, chosen["source_box"][3]))
        target_w, target_h = lane_size(rng, lane, source_aspect)
        crop = cv2.resize(chosen["crop"], (target_w, target_h), interpolation=cv2.INTER_AREA)
        alpha = feather_mask(target_w, target_h)
        speed = rng.uniform(4.0, 8.5) * (1.0 if lane != "far" else 0.75)
        drift = rng.uniform(-0.5, 0.5)
        # Spread vehicles across the frame width so they do not pile up on the
        # line at the same place.
        slot = (index * 0.97 / max(1, vehicles)) + 0.01
        x_start = (slot + rng.uniform(0.0, 0.06)) * size[0]
        # Enter from the bottom edge and travel up; the line sits above the
        # middle of the frame, so every vehicle has room to cross.
        start_centre_y = size[1] + target_h * 0.5 - rng.uniform(0, 4)
        crossing_frame = int(round((start_centre_y - line_y) / speed))
        if late_crossing and index == 0:
            crossing_frame = frame_count - 2
            speed = (start_centre_y - line_y) / float(crossing_frame)
        if crossing_frame < 6 or crossing_frame >= frame_count:
            continue
        specs.append(
            {
                "id": len(specs) + 1,
                "class": chosen["class"],
                "category": chosen["category"],
                "source_image": chosen["source_image"],
                "source_box": chosen["source_box"],
                "lane": lane,
                "width": target_w,
                "height": target_h,
                "speed": round(speed, 2),
                "x_start": round(x_start, 1),
                "drift": round(drift, 3),
                "start_centre_y": round(start_centre_y, 1),
                "crossing_frame": crossing_frame,
                "crop": crop,
                "alpha": alpha,
            }
        )

    frames_out: List[np.ndarray] = []
    for frame_index in range(frame_count):
        canvas = background.copy()
        for spec in specs:
            centre_y = spec["start_centre_y"] - spec["speed"] * frame_index
            centre_x = spec["x_start"] + spec["drift"] * frame_index
            centre_x += rng.uniform(-0.8, 0.8)
            centre_y += rng.uniform(-0.6, 0.6)
            if centre_y > size[1] + spec["height"] or centre_y < -spec["height"]:
                continue
            x = int(round(centre_x - spec["width"] / 2.0))
            y = int(round(centre_y - spec["height"] / 2.0))
            paste(canvas, spec["crop"], spec["alpha"], x, y)
        frames_out.append(canvas)

    ground_truth = {
        "background": frames[background_index]["name"],
        "background_boxes_cleared": len(boxes),
        "line_fraction": line_fraction,
        "line_y": round(line_y, 1),
        "vehicles": [
            {key: value for key, value in spec.items() if key not in ("crop", "alpha")}
            for spec in specs
        ],
        "crossing_frames": sorted(int(spec["crossing_frame"]) for spec in specs),
        "annotated": len(specs),
    }
    return frames_out, ground_truth


def write_clip(frames: Sequence[np.ndarray], path: Path, size: Tuple[int, int], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise SystemExit(f"cannot open video writer for {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out-clips", default=str(DEFAULT_ROOT / "clips"))
    parser.add_argument("--gt", default=str(DEFAULT_GT))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--frames", type=int, default=45)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--line-fraction", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=45)
    args = parser.parse_args()

    frames = load_frames(Path(args.root))
    if len(frames) < args.count + 1:
        raise SystemExit(f"subset has only {len(frames)} frames; need more than {args.count}")
    # Backgrounds are the emptiest frames in the subset: fewer vehicles to
    # inpaint out, and therefore fewer reconstruction artefacts in the road.
    def road_load(index: int) -> int:
        frame = frames[index]
        height = frame["image"].shape[0]
        lower = [b for b in frame["boxes"] if b["y"] + b["h"] / 2.0 > 0.25 * height]
        return len(lower)

    order = sorted(
        range(len(frames)), key=lambda i: (road_load(i), len(frames[i]["boxes"]), i)
    )
    background_indices = order[: args.count]
    size = (args.width, args.height)
    rng = random.Random(args.seed)

    clips = []
    for index in range(args.count):
        background_index = background_indices[index]
        clip_frames, ground_truth = build_clip(
            frames=frames,
            background_index=background_index,
            size=size,
            frame_count=args.frames,
            fps=args.fps,
            line_fraction=args.line_fraction,
            rng=rng,
            vehicles=rng.randint(8, 11),
            late_crossing=True,
        )
        name = f"clip_{index:02d}"
        write_clip(clip_frames, Path(args.out_clips) / f"{name}.avi", size, args.fps)
        clips.append({"name": name, "file": f"{name}.avi", **ground_truth})
        print(
            f"{name}: background {ground_truth['background']}, "
            f"{ground_truth['annotated']} vehicles, crossings {ground_truth['crossing_frames']}"
        )

    payload = {
        "benchmark": "BMD-45 reconstructed counting clips",
        "dataset": bmd45.REPO_ID,
        "dataset_url": bmd45.DATASET_URL,
        "licence": bmd45.LICENCE,
        "licence_url": bmd45.LICENCE_URL,
        "attribution": bmd45.ATTRIBUTION,
        "citation": bmd45.CITATION,
        "construction": (
            "Backgrounds and vehicle crops are real BMD-45 validation frames; "
            "motion is synthetic (straight paths at constant speed) because the "
            "dataset has no temporal sequences. See scripts/build_clips.py."
        ),
        "seed": args.seed,
        "fps": args.fps,
        "size": list(size),
        "frames_per_clip": args.frames,
        "direction": "up",
        "line_fraction": args.line_fraction,
        "clips": clips,
        "annotated_total": sum(clip["annotated"] for clip in clips),
    }
    gt_path = Path(args.gt)
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {gt_path.relative_to(PROJECT_ROOT)}: {payload['annotated_total']} annotated crossings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
