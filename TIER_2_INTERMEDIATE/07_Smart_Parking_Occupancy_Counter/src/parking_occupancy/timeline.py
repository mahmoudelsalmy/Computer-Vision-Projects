"""Occupancy timeline recording (CSV and JSON)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .pipeline import FrameResult

CSV_COLUMNS = [
    "frame_index",
    "timestamp_s",
    "bay_id",
    "score",
    "raw_occupied",
    "smoothed_occupied",
    "frame_occupied_count",
    "frame_occupancy_rate",
]


class TimelineRecorder:
    """Collects frame results and writes them as a per-bay timeline."""

    def __init__(self) -> None:
        self._frames: list[FrameResult] = []

    @property
    def frames(self) -> list[FrameResult]:
        return list(self._frames)

    def add(self, result: FrameResult) -> None:
        self._frames.append(result)

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
            for frame in self._frames:
                for observation in frame.observations:
                    writer.writerow([
                        frame.frame_index,
                        "" if frame.timestamp_s is None else f"{frame.timestamp_s:.3f}",
                        observation.bay_id,
                        f"{observation.score:.6f}",
                        int(observation.raw_occupied),
                        int(observation.smoothed_occupied),
                        frame.occupied_count,
                        f"{frame.occupancy_rate:.6f}",
                    ])
        return path

    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "frames": [
                {
                    "frame_index": frame.frame_index,
                    "timestamp_s": frame.timestamp_s,
                    "occupied_count": frame.occupied_count,
                    "occupancy_rate": round(frame.occupancy_rate, 6),
                    "bays": {
                        observation.bay_id: {
                            "score": round(observation.score, 6),
                            "raw_occupied": observation.raw_occupied,
                            "smoothed_occupied": observation.smoothed_occupied,
                        }
                        for observation in frame.observations
                    },
                }
                for frame in self._frames
            ],
            "summary": self.summary(),
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    def summary(self) -> dict:
        if not self._frames:
            return {"frames": 0, "bays": 0}
        bay_ids = [observation.bay_id for observation in self._frames[0].observations]
        per_bay = {}
        for bay_id in bay_ids:
            states = [
                next(o.smoothed_occupied for o in frame.observations if o.bay_id == bay_id)
                for frame in self._frames
            ]
            per_bay[bay_id] = round(sum(states) / len(states), 6)
        rates = [frame.occupancy_rate for frame in self._frames]
        return {
            "frames": len(self._frames),
            "bays": len(bay_ids),
            "mean_occupancy_rate": round(sum(rates) / len(rates), 6),
            "min_occupancy_rate": round(min(rates), 6),
            "max_occupancy_rate": round(max(rates), 6),
            "per_bay_occupancy_rate": per_bay,
        }
