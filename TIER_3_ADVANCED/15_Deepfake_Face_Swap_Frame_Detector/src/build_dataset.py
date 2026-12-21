"""Build the manipulation dataset used for training, validation and evaluation.

Source imagery
--------------
Base faces come from UTKFace (Zhang, Song, Qi and Liu, "Age Progression /
Regression by Conditional Adversarial Autoencoder", CVPR 2017), distributed as
200x200 aligned face chips. UTKFace is released by its authors for
non-commercial research use; the images are never committed to this repository
and are not redistributed with it. See ``docs/dataset_card.md``.

What is generated
-----------------
Every base identity is turned into several frames. For each frame two samples
are produced from the same base: an unmanipulated frame (label 0) and a
manipulated frame (label 1). Because both classes are built from the same base
image with the same finalisation pipeline, the only systematic difference
between them is the manipulation.

Splits are made over base identities, so no identity appears in more than one
split.

Families
--------
``swap_alpha``     trained on, and used for in-domain testing.
``swap_seamless``  never trained on; cross-generator transfer.
``recompress``     never trained on; cross-tampering-type transfer.
``control``        both classes are unmanipulated; a spurious-signal control.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import face_detect, manipulations
from .face_detect import HaarFaceDetector

SPLIT_FRACTIONS = {"train": 0.68, "val": 0.16, "test": 0.16}
SPLIT_SEED_OFFSETS = {"train": 0, "val": 1, "test": 2}


def _list_chips(source_dir: str) -> List[str]:
    patterns = [
        os.path.join(source_dir, "*.jpg"),
        os.path.join(source_dir, "**", "*.jpg"),
    ]
    paths: List[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern, recursive=True))
    return sorted(set(paths))


def _load_chips(paths: Sequence[str], count: int, seed: int) -> Tuple[List[np.ndarray], List[str]]:
    """Load ``count`` decodable 200x200 chips in a deterministic order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    chips: List[np.ndarray] = []
    names: List[str] = []
    for index in order:
        if len(chips) >= count:
            break
        path = paths[int(index)]
        image = cv2.imread(path)
        if image is None or image.shape != (manipulations.CHIP_SIZE,) * 2 + (3,):
            continue
        chips.append(image)
        names.append(os.path.basename(path))
    if len(chips) < count:
        raise RuntimeError(
            f"Only {len(chips)} usable chips found in the source directory, needed {count}"
        )
    return chips, names


def _split_indices(count: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    order = rng.permutation(count)
    n_train = int(round(count * SPLIT_FRACTIONS["train"]))
    n_val = int(round(count * SPLIT_FRACTIONS["val"]))
    return {
        "train": np.sort(order[:n_train]),
        "val": np.sort(order[n_train:n_train + n_val]),
        "test": np.sort(order[n_train + n_val:]),
    }


def _face_box_in_padded_chip(
    chip: np.ndarray, detector: HaarFaceDetector
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Detect the face once per base chip, in the padded coordinate system."""
    padded = manipulations.extend_border(chip, manipulations.PAD)
    boxes = detector.detect(padded)
    if boxes:
        return boxes[0], True
    # Fallback: the chip is already an aligned face crop, so the face is the
    # padded region itself. Recorded in the manifest so the rate is reported.
    return (manipulations.PAD, manipulations.PAD, manipulations.CHIP_SIZE, manipulations.CHIP_SIZE), False


def _crop_from_frame(
    frame: np.ndarray,
    box_padded: Tuple[int, int, int, int],
    offset: Tuple[int, int],
    size: int,
    margin: float,
) -> np.ndarray:
    x, y, w, h = box_padded
    dx, dy = offset
    return face_detect.crop_face(frame, (x - dx, y - dy, w, h), size=size, margin=margin)


def _build_stills(
    chips: Sequence[np.ndarray],
    indices: np.ndarray,
    families: Sequence[str],
    frames_per_base: int,
    seed: int,
    crop_size: int,
    margin: float,
    box_map: Dict[int, Tuple[Tuple[int, int, int, int], bool]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Generate still samples for one split and one or more manipulation families.

    Each frame contributes one unmanipulated sample (label 0) and one
    manipulated sample (label 1) to every requested family.
    """
    outputs: Dict[str, Dict[str, List[np.ndarray]]] = {
        family: {"X": [], "y": [], "strength": [], "base_id": []} for family in families
    }

    for position, base_index in enumerate(indices):
        base_index = int(base_index)
        chip = chips[base_index]
        box_padded = box_map[base_index][0]
        donor_index = int(indices[(position + 1) % len(indices)])
        if donor_index == base_index:
            donor_index = int(indices[(position + 2) % len(indices)])
        donor = chips[donor_index]

        for frame_index in range(frames_per_base):
            sequence = np.random.SeedSequence([seed, base_index, frame_index])
            manip_seed, real_seed, manipulated_seed = sequence.spawn(3)

            # Label 0: the untouched base identity, finalised like every other frame.
            real_frame, real_offset = manipulations.make_frame(
                chip, np.random.default_rng(real_seed)
            )
            real_crop = _crop_from_frame(
                real_frame, box_padded, real_offset, crop_size, margin
            )

            # Label 1: one manipulated sample per family.
            for family in families:
                rng = np.random.default_rng(manip_seed)
                if family == "control":
                    # Negative control: a second unmanipulated frame, labelled 1.
                    strength = 0.0
                    image = chip
                else:
                    strength = float(rng.choice(manipulations.STRENGTHS))
                    image = manipulations.apply_family(chip, donor, family, rng, strength)
                frame, offset = manipulations.make_frame(
                    image, np.random.default_rng(manipulated_seed)
                )
                manipulated_crop = _crop_from_frame(
                    frame, box_padded, offset, crop_size, margin
                )
                store = outputs[family]
                store["X"].append(real_crop)
                store["y"].append(0)
                store["strength"].append(0.0)
                store["base_id"].append(base_index)
                store["X"].append(manipulated_crop)
                store["y"].append(1)
                store["strength"].append(strength)
                store["base_id"].append(base_index)

    packed: Dict[str, Dict[str, np.ndarray]] = {}
    for family, store in outputs.items():
        packed[family] = {
            "X": np.stack(store["X"]).astype(np.uint8),
            "y": np.asarray(store["y"], dtype=np.int8),
            "strength": np.asarray(store["strength"], dtype=np.float32),
            "base_id": np.asarray(store["base_id"], dtype=np.int32),
        }
    return packed


def _write_videos(
    chips: Sequence[np.ndarray],
    indices: np.ndarray,
    out_dir: str,
    families: Sequence[str],
    frames_per_video: int,
    seed: int,
    box_map: Dict[int, Tuple[Tuple[int, int, int, int], bool]],
) -> List[Dict[str, object]]:
    """Write one video per (base, family, label) and return a manifest of them."""
    os.makedirs(out_dir, exist_ok=True)
    rows: List[Dict[str, object]] = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for position, base_index in enumerate(indices):
        base_index = int(base_index)
        chip = chips[base_index]
        donor_index = int(indices[(position + 1 + position % max(1, len(indices) - 1)) % len(indices)])
        if donor_index == base_index:
            donor_index = int(indices[(position + 2) % len(indices)])
        donor = chips[donor_index]
        video_strength = float(manipulations.STRENGTHS[position % len(manipulations.STRENGTHS)])

        for family in ["real"] + list(families):
            label = 0 if family == "real" else 1
            name = f"{family}_label{label}_base{base_index:05d}.mp4"
            path = os.path.join(out_dir, name)
            writer = cv2.VideoWriter(
                path, fourcc, 12.0,
                (manipulations.FRAME_SIZE, manipulations.FRAME_SIZE),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {path}")
            for frame_index in range(frames_per_video):
                sequence = np.random.SeedSequence([seed + 999, base_index, frame_index])
                manip_seed, frame_seed = sequence.spawn(2)
                if family == "real":
                    image = chip
                else:
                    rng = np.random.default_rng(manip_seed)
                    strength = float(np.clip(video_strength + rng.normal(0, 0.05), 0.2, 1.0))
                    image = manipulations.apply_family(chip, donor, family, rng, strength)
                frame, _ = manipulations.make_frame(image, np.random.default_rng(frame_seed))
                writer.write(frame)
            writer.release()
            rows.append({
                "file": name,
                "family": family,
                "label": label,
                "base_id": base_index,
                "frames": frames_per_video,
                "strength": 0.0 if family == "real" else round(video_strength, 3),
            })
    return rows


def _read_cache(cache_path: str):
    """Read the base-chip cache as plain arrays, or return None.

    The cache holds image chips, face boxes and file names. It is written as
    fixed-width unicode plus numeric arrays, so reading it never has to unpickle
    anything; a cache written by an older build (object arrays) fails to load and
    is rebuilt instead.
    """
    if not os.path.exists(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            chips = cached["chips"]
            boxes = cached["boxes"]
            found = cached["found"]
            names = [str(name) for name in cached["names"]]
    except (ValueError, KeyError, OSError) as error:
        print(f"ignoring unreadable cache {cache_path} ({error}); rebuilding it")
        return None
    box_map = {
        index: (tuple(int(v) for v in boxes[index]), bool(found[index]))
        for index in range(len(chips))
    }
    return chips, names, box_map


def _prepare_bases(
    source_dir: str, out_dir: str, seed: int, n_bases: int
) -> Tuple[np.ndarray, List[str], Dict[int, Tuple[Tuple[int, int, int, int], bool]]]:
    """Load base chips and detect one face box per chip, caching the result."""
    cache_path = os.path.join(out_dir, "bases_cache.npz")
    cached = _read_cache(cache_path)
    if cached is not None:
        return cached

    paths = _list_chips(source_dir)
    if not paths:
        raise RuntimeError(f"No images found under {source_dir}")
    chips_list, names = _load_chips(paths, n_bases, seed)
    detector = HaarFaceDetector()
    box_map = {}
    for index in range(len(chips_list)):
        box_map[index] = _face_box_in_padded_chip(chips_list[index], detector)
    chips = np.stack(chips_list).astype(np.uint8)
    boxes = np.asarray([box_map[i][0] for i in range(len(chips_list))], dtype=np.int32)
    found = np.asarray([box_map[i][1] for i in range(len(chips_list))], dtype=bool)
    np.savez(cache_path, chips=chips, boxes=boxes, found=found,
             names=np.asarray(names, dtype=str))
    return chips, names, box_map


def build(
    source_dir: str,
    out_dir: str,
    seed: int = 2024,
    n_bases: int = 900,
    frames_per_base: int = 5,
    crop_size: int = 96,
    margin: float = 0.05,
    videos_per_family: int = 24,
    video_frames: int = 16,
    stages: Sequence[str] = ("train", "val", "test", "videos"),
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    chips, names, box_map = _prepare_bases(source_dir, out_dir, seed, n_bases)
    n_bases = int(len(chips))
    splits = _split_indices(n_bases, seed)

    detector = HaarFaceDetector()
    detected = sum(1 for _, ok in box_map.values() if ok)
    manifest: Dict[str, object] = {
        "seed": seed,
        "source_dir": source_dir,
        "n_bases": n_bases,
        "frames_per_base": frames_per_base,
        "crop_size": crop_size,
        "crop_margin": margin,
        "strengths": list(manipulations.STRENGTHS),
        "split_sizes": {name: int(len(idx)) for name, idx in splits.items()},
        "detector": {
            "type": "Haar cascade (haarcascade_frontalface_default.xml)",
            "scale_factor": detector.scale_factor,
            "min_neighbors": detector.min_neighbors,
            "min_face_pixels": detector.min_face_pixels,
            "detections_per_base": int(detected),
            "fallbacks_per_base": int(n_bases - detected),
        },
        "datasets": {},
        "videos": {},
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            previous = json.load(handle)
        manifest["datasets"] = previous.get("datasets", {})
        manifest["videos"] = previous.get("videos", {})

    split_families = {
        "train": ["swap_alpha"],
        "val": ["swap_alpha"],
        "test": ["swap_alpha", "swap_seamless", "recompress", "control"],
    }
    for split in ("train", "val", "test"):
        if split not in stages:
            continue
        packed = _build_stills(
            chips, splits[split], split_families[split], frames_per_base,
            seed + SPLIT_SEED_OFFSETS[split], crop_size, margin, box_map,
        )
        for family, arrays in packed.items():
            filename = f"stills_{split}_{family}.npz"
            np.savez(os.path.join(out_dir, filename), **arrays)
            manifest["datasets"][f"{split}_{family}"] = {
                "file": filename,
                "n": int(arrays["y"].shape[0]),
                "n_manipulated": int(arrays["y"].sum()),
                "n_real": int((arrays["y"] == 0).sum()),
            }
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        print("[build] split=%s written" % split, flush=True)

    if "videos" in stages:
        video_indices = splits["test"][:videos_per_family]
        rows = _write_videos(
            chips, video_indices, os.path.join(out_dir, "videos"),
            ["swap_alpha", "swap_seamless", "recompress"], video_frames, seed, box_map,
        )
        with open(os.path.join(out_dir, "videos.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        manifest["videos"] = {
            "count": len(rows),
            "frames_per_video": video_frames,
            "bases": int(len(video_indices)),
            "file": "videos.csv",
        }
        print("[build] videos=%d written" % len(rows), flush=True)

    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "base_names.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(names))
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, help="Directory of UTKFace 200x200 chips")
    parser.add_argument("--out", default="data/generated")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--n-bases", type=int, default=900)
    parser.add_argument("--frames-per-base", type=int, default=5)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--videos-per-family", type=int, default=24)
    parser.add_argument("--video-frames", type=int, default=16)
    parser.add_argument(
        "--stages", default="train,val,test,videos",
        help="Comma-separated subset of: train,val,test,videos",
    )
    args = parser.parse_args(argv)

    manifest = build(
        source_dir=args.source_dir,
        out_dir=args.out,
        seed=args.seed,
        n_bases=args.n_bases,
        frames_per_base=args.frames_per_base,
        crop_size=args.crop_size,
        margin=args.margin,
        videos_per_family=args.videos_per_family,
        video_frames=args.video_frames,
        stages=[item.strip() for item in args.stages.split(",") if item.strip()],
    )
    print(json.dumps(manifest["datasets"], indent=2))
    print(json.dumps(manifest["videos"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
