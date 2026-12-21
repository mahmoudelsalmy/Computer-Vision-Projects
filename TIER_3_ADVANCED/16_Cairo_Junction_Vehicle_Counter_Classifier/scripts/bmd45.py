"""Shared helpers for the BMD-45 subset used by this project.

BMD-45 is a large-scale vehicle-detection benchmark of 1920x1080 CCTV frames
from 3,679 operational cameras in Bengaluru. Only a bounded, deterministic
subset is downloaded here; the dataset archive is never committed.

* Dataset: https://huggingface.co/datasets/weizhiweide1/BMD-45
* Licence: CC BY 4.0
* Citation: Sharma et al., "BMD-45: Bengaluru Mobility Dataset for Large-Scale
  Vehicle Detection from Urban CCTV", CVPR Findings 2026.

The frames are single stills sampled from long recordings, so the dataset holds
no temporal sequences: nothing in it can be used as a video clip directly.
``scripts/build_clips.py`` documents how the counting benchmark is assembled
from these frames.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ID = "weizhiweide1/BMD-45"
DATASET_URL = f"https://huggingface.co/datasets/{REPO_ID}"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = (
    "BMD-45 (Bengaluru Mobility Dataset) by Akash Sharma, Chinmay Mhatre, "
    "Sankalp Gawali, Ruthvik Bokkasam, Brij Kishore, Vishwajeet Pattanaik, "
    "Tarun Rambha, Abdul R. Pinjari, Vijay Kovvali, Anirban Chakraborty, "
    "Punit Rathore, Raghu Krishnapuram and Yogesh Simmhan (CVPR Findings 2026), "
    "licensed CC BY 4.0"
)
CITATION = (
    "@inproceedings{bmd45_2026, title = {BMD-45: Bengaluru Mobility Dataset for "
    "Large-Scale Vehicle Detection from Urban CCTV}, author = {Sharma, Akash and "
    "Mhatre, Chinmay and Gawali, Sankalp and Bokkasam, Ruthvik and Kishore, Brij "
    "and Pattanaik, Vishwajeet and Rambha, Tarun and Pinjari, Abdul R. and "
    "Kovvali, Vijay and Chakraborty, Anirban and Rathore, Punit and Krishnapuram, "
    "Raghu and Simmhan, Yogesh}, booktitle = {Proceedings of the IEEE/CVF "
    "Conference on Computer Vision and Pattern Recognition Findings (CVPRF26)}, "
    "year = {2026}}"
)

SPLIT = "BMD-45-Val"
RESOLUTION = (1920, 1080)

#: The dataset's own 14-class taxonomy.
CLASS_NAMES: Sequence[str] = (
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "Tempo-traveller",
    "Bicycle",
    "Van",
    "Other",
)

#: Collapse of the 14 fine classes onto the three the pipeline reports.
#: Three-wheelers and bicycles are grouped with two-wheelers, because the
#: pipeline's ``motorcycle`` class is "a small, narrow road user".
CLASS_GROUPS: Dict[str, str] = {
    "Hatchback": "car",
    "Sedan": "car",
    "SUV": "car",
    "MUV": "car",
    "Van": "car",
    "LCV": "car",
    "Bus": "bus_truck",
    "Truck": "bus_truck",
    "Mini-bus": "bus_truck",
    "Tempo-traveller": "bus_truck",
    "Two-wheeler": "motorcycle",
    "Three-wheeler": "motorcycle",
    "Bicycle": "motorcycle",
    "Other": "other",
}


def raw_url(relative_path: str) -> str:
    return f"{DATASET_URL}/resolve/main/{relative_path}"


def download(url: str, target: Path, force: bool = False) -> Path:
    """Download ``url`` to ``target`` unless the file is already there."""
    target = Path(target)
    if target.exists() and target.stat().st_size > 0 and not force:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    target.write_bytes(data)
    return target


def load_coco(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def boxes_by_image(coco: Dict[str, object]) -> Dict[int, List[Dict[str, object]]]:
    """Group COCO annotations by image id, keeping class names and boxes."""
    categories = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
    grouped: Dict[int, List[Dict[str, object]]] = {}
    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        x, y, w, h = (float(v) for v in annotation["bbox"])
        grouped.setdefault(image_id, []).append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "category": categories[int(annotation["category_id"])],
            }
        )
    return grouped


def select_subset(
    coco: Dict[str, object], count: int, min_boxes: int = 3, max_boxes: int = 22
) -> List[Dict[str, object]]:
    """Deterministically pick ``count`` frames spread over the whole split.

    Frames are sorted by image id and sampled on an even stride, so the subset
    covers the split rather than its first page. Frames with almost nothing in
    them (too little scene to rebuild) or with very many vehicles (hard to clear
    for a background) are skipped.
    """
    grouped = boxes_by_image(coco)
    candidates = [
        image
        for image in sorted(coco["images"], key=lambda item: int(item["id"]))
        if min_boxes <= len(grouped.get(int(image["id"]), [])) <= max_boxes
    ]
    if len(candidates) < count:
        raise SystemExit(f"only {len(candidates)} usable frames, need {count}")
    stride = len(candidates) / float(count)
    chosen = [candidates[int(i * stride)] for i in range(count)]
    return [
        {
            "id": int(image["id"]),
            "file_name": str(image["file_name"]),
            "width": int(image["width"]),
            "height": int(image["height"]),
            "boxes": grouped.get(int(image["id"]), []),
        }
        for image in chosen
    ]


def class_histogram(frames: Sequence[Dict[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for frame in frames:
        for box in frame["boxes"]:
            counts[box["category"]] = counts.get(box["category"], 0) + 1
    return dict(sorted(counts.items()))


def subset_paths(root: Path) -> Dict[str, Path]:
    root = Path(root)
    return {
        "root": root,
        "images": root / "images",
        "coco": root / "_annotations.coco.json",
        "manifest": root / "subset.json",
    }


def load_manifest(root: Path) -> Optional[Dict[str, object]]:
    path = subset_paths(root)["manifest"]
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
