"""Derive fixed bay ROIs and per-frame ground truth from PKLot annotations.

PKLot labels every parking space in every frame with an axis-aligned box and a
category (``occupied`` / ``vacant``). Each of the three cameras is static, so
the spaces sit at almost identical pixel positions in every frame of a
camera-day. This script turns that property into the two artefacts the
pipeline needs:

* ``rois.json`` - one fixed polygon per bay, from the median box of the bay
  across the frames of that camera's geometry-only camera-days. Those frames
  take no part in any reported evaluation: a bay outline measured on the frames
  the detector is then scored on is evaluation leakage, so the geometry comes
  from ``calibration`` and ``geometry`` sequences only, and the script refuses
  to run for a camera that has neither;
* ``ground_truth.json`` - per frame, per bay, the label of the box that
  occupies that bay, or ``null`` when the frame has no box for it.

Run ``scripts/fetch_pklot.py`` first.

    python scripts/prepare_pklot.py
    python scripts/prepare_pklot.py --centre-tolerance 10 --min-support 0.5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from parking_occupancy.rois import BayRoi, save_rois  # noqa: E402

DATA_DIR = Path("data/input/pklot")
LABEL_OCCUPIED = 1
LABEL_EMPTY = 0


@dataclass
class Cluster:
    boxes: list[tuple[float, float, float, float]]
    frames: set[str]

    @property
    def centre(self) -> tuple[float, float]:
        xs = [box[0] + box[2] / 2 for box in self.boxes]
        ys = [box[1] + box[3] / 2 for box in self.boxes]
        return statistics.fmean(xs), statistics.fmean(ys)


def load_sequences(data_dir: Path) -> list[dict]:
    sequences = []
    for annotations_path in sorted(data_dir.glob("*/annotations.json")):
        payload = json.loads(annotations_path.read_text(encoding="utf-8"))
        payload["_path"] = annotations_path.parent
        sequences.append(payload)
    if not sequences:
        raise SystemExit(f"no annotations.json found under {data_dir}; run scripts/fetch_pklot.py")
    return sequences


def cluster_boxes(sequences: list[dict], tolerance: float) -> list[Cluster]:
    clusters: list[Cluster] = []
    for sequence in sequences:
        for frame in sequence["frames"]:
            for box in frame["boxes"]:
                x, y, w, h = (float(value) for value in box)
                cx, cy = x + w / 2, y + h / 2
                best = None
                best_distance = tolerance
                for cluster in clusters:
                    ccx, ccy = cluster.centre
                    distance = ((ccx - cx) ** 2 + (ccy - cy) ** 2) ** 0.5
                    if distance < best_distance:
                        best, best_distance = cluster, distance
                if best is None:
                    clusters.append(Cluster(boxes=[(x, y, w, h)], frames={frame["file_name"]}))
                else:
                    best.boxes.append((x, y, w, h))
                    best.frames.add(frame["file_name"])
    return clusters


def assign_bay_ids(clusters: list[Cluster], row_tolerance: float) -> list[tuple[str, Cluster]]:
    """Order bays top-to-bottom, then left-to-right, and give them stable ids."""
    ordered = sorted(clusters, key=lambda cluster: cluster.centre[1])
    rows: list[list[Cluster]] = []
    for cluster in ordered:
        if rows and abs(cluster.centre[1] - rows[-1][-1].centre[1]) <= row_tolerance:
            rows[-1].append(cluster)
        else:
            rows.append([cluster])
    named: list[tuple[str, Cluster]] = []
    index = 1
    for row in rows:
        for cluster in sorted(row, key=lambda item: item.centre[0]):
            named.append((f"bay_{index:03d}", cluster))
            index += 1
    return named


def median_polygon(cluster: Cluster) -> np.ndarray:
    xs = [box[0] for box in cluster.boxes]
    ys = [box[1] for box in cluster.boxes]
    ws = [box[2] for box in cluster.boxes]
    hs = [box[3] for box in cluster.boxes]
    x, y, w, h = (statistics.median(values) for values in (xs, ys, ws, hs))
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def label_frames(sequence: dict, bays: list[tuple[str, BayRoi]], tolerance: float) -> dict:
    frames = []
    for frame in sequence["frames"]:
        labels: dict[str, int | None] = {}
        for bay_id, roi in bays:
            bcx, bcy = roi.centroid
            best_label = None
            best_distance = tolerance
            for box, category in zip(frame["boxes"], frame["categories"]):
                x, y, w, h = (float(value) for value in box)
                cx, cy = x + w / 2, y + h / 2
                distance = ((cx - bcx) ** 2 + (cy - bcy) ** 2) ** 0.5
                if distance < best_distance:
                    best_distance = distance
                    best_label = LABEL_OCCUPIED if category == "occupied" else LABEL_EMPTY
            labels[bay_id] = best_label
        frames.append({
            "file_name": frame["file_name"],
            "timestamp": frame["timestamp"],
            "labels": labels,
        })
    return {"sequence": sequence["sequence"], "camera": sequence["camera"],
            "weather": sequence["weather"], "role": sequence["role"], "frames": frames}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--centre-tolerance", type=float, default=10.0,
                        help="max centre distance in px for a box to join a bay (default: 10)")
    parser.add_argument("--row-tolerance", type=float, default=25.0,
                        help="max vertical distance in px for bays to share a row (default: 25)")
    parser.add_argument("--min-support", type=float, default=0.5,
                        help="fraction of frames a bay must appear in to be kept (default: 0.5)")
    parser.add_argument("--roi-roles", default="calibration,geometry",
                        help="sequence roles whose frames define the bay polygons (default: "
                             "calibration,geometry; evaluated sequences are never used)")
    args = parser.parse_args(argv)

    sequences = load_sequences(args.data_dir)
    by_camera: dict[str, list[dict]] = {}
    for sequence in sequences:
        by_camera.setdefault(sequence["camera"], []).append(sequence)

    geometry_roles = {role.strip() for role in args.roi_roles.split(",") if role.strip()}

    for camera, camera_sequences in sorted(by_camera.items()):
        geometry_sequences = [sequence for sequence in camera_sequences
                              if sequence["role"] in geometry_roles]
        if not geometry_sequences:
            raise SystemExit(
                f"{camera}: no sequence with role in {sorted(geometry_roles)}; the bay "
                "polygons would have to come from frames that are part of the reported "
                "evaluation. Fetch a geometry-only camera-day with scripts/fetch_pklot.py."
            )
        clusters = cluster_boxes(geometry_sequences, args.centre_tolerance)
        frame_names = {frame["file_name"] for sequence in geometry_sequences
                       for frame in sequence["frames"]}
        print(f"{camera}: bay geometry from "
              f"{', '.join(sequence['sequence'] for sequence in geometry_sequences)} "
              f"({len(frame_names)} frames)")
        kept = [cluster for cluster in clusters
                if len(cluster.frames) >= args.min_support * len(frame_names)]
        dropped = len(clusters) - len(kept)
        named = assign_bay_ids(kept, args.row_tolerance)
        bays = [(bay_id, BayRoi(bay_id=bay_id, polygon=median_polygon(cluster)))
                for bay_id, cluster in named]

        out_dir = args.data_dir / camera
        save_rois(out_dir / "rois.json", [roi for _, roi in bays])

        labelled = 0
        total = 0
        positives = 0
        ground_truth = {"camera": camera,
                        "source": "PKLot per-frame space annotations",
                        "roi_source": [sequence["sequence"] for sequence in geometry_sequences],
                        "bays": [bay_id for bay_id, _ in bays],
                        "sequences": {}}
        for sequence in camera_sequences:
            payload = label_frames(sequence, bays, args.centre_tolerance)
            ground_truth["sequences"][sequence["sequence"]] = payload
            for frame in payload["frames"]:
                for value in frame["labels"].values():
                    total += 1
                    if value is not None:
                        labelled += 1
                        positives += value
        (out_dir / "ground_truth.json").write_text(
            json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8")

        print(f"{camera}: {len(bays)} bays from {len(frame_names)} frames "
              f"({dropped} clusters below support threshold)")
        print(f"  labels: {labelled}/{total} bay-frames labelled "
              f"({labelled / total * 100:.1f}%), {positives / max(labelled, 1) * 100:.1f}% occupied")
        print(f"  wrote {out_dir / 'rois.json'} and {out_dir / 'ground_truth.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
