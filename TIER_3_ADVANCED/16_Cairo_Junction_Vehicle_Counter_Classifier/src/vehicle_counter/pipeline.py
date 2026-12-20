"""Video pipeline: detection -> tracking -> line counting -> classification.

The class :class:`VideoProcessor` owns one video stream. The stages stay in
separate objects so the CLI, the evaluation scripts and the tests all exercise
the same code path.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .classifier import CLASSES, VehicleClassifier, crop_vehicle, extract_features
from .counter import CrossingEvent, LineCrossingCounter
from .detector import DetectorConfig, ForegroundDetector
from .tracker import Tracker, TrackerConfig

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (90, 220, 90),
    "bus_truck": (60, 170, 255),
    "motorcycle": (255, 120, 255),
    "unclassified": (200, 200, 200),
}


@dataclass
class PipelineConfig:
    """Configuration of the whole pipeline."""

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    #: Fraction of the frame height where the counting line sits (0 = top).
    line_fraction: float = 0.70
    #: Absolute line position in pixels; overrides ``line_fraction``.
    line_y: Optional[float] = None
    direction: str = "down"
    margin_scale: float = 0.15
    min_margin: float = 3.0
    #: Frames within which a fragment reappearing above the line is stitched to
    #: the track that vanished below it (0 disables stitching).
    stitch_window: int = 0
    #: Maximum horizontal distance, in pixels, for a stitch.
    stitch_distance: float = 25.0
    #: Frames a track may fall short of the line and still be counted, using its
    #: constant-velocity prediction (0 disables extrapolated crossings).
    extrapolate_frames: int = 12
    #: Minimum speed, in pixels per frame, for an extrapolated crossing.
    extrapolate_min_speed: float = 1.5
    #: Hits a track needs before its crossing may be extrapolated.
    extrapolate_min_hits: int = 3
    #: Frames dropped from the start of the stream (corrupt first frame etc.).
    skip_frames: int = 0
    #: Boxes smaller than this are not classified (too few pixels to be useful).
    classify_min_area: float = 250.0
    #: Plausible single-vehicle box size. Merged blobs and fragments fall
    #: outside it and are reported as ``unclassified`` instead of guessed at.
    classify_min_width: float = 18.0
    classify_max_width: float = 70.0
    classify_min_height: float = 12.0
    classify_max_height: float = 60.0
    classify_min_aspect: float = 0.7
    classify_max_aspect: float = 2.8
    #: Classify every n-th frame of a track (1 = every frame).
    classify_every: int = 1
    draw: bool = True
    trail_length: int = 15
    max_frames: Optional[int] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.line_fraction <= 1.0:
            raise ValueError("line_fraction must be within [0, 1]")
        if self.skip_frames < 0:
            raise ValueError("skip_frames must be non-negative")
        if self.classify_every < 1:
            raise ValueError("classify_every must be at least 1")


class VideoProcessor:
    """Runs the full pipeline over one video file."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        classifier: Optional[VehicleClassifier] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.classifier = classifier
        self.detector = ForegroundDetector(self.config.detector)
        self.tracker = Tracker(self.config.tracker)

    # -- helpers ------------------------------------------------------------
    def _resolve_line(self, height: int) -> float:
        if self.config.line_y is not None:
            return float(self.config.line_y)
        return float(round(height * self.config.line_fraction))

    def _classify_track(self, frame: np.ndarray, track, frame_index: int) -> None:
        """Accumulate class probabilities over the life of a track."""
        if self.classifier is None:
            return
        if track.area < self.config.classify_min_area:
            return
        _, _, width, height = track.bbox
        aspect = width / height if height else 0.0
        if not (self.config.classify_min_width <= width <= self.config.classify_max_width):
            return
        if not (self.config.classify_min_height <= height <= self.config.classify_max_height):
            return
        if not (self.config.classify_min_aspect <= aspect <= self.config.classify_max_aspect):
            return
        if self.config.classify_every > 1 and (frame_index % self.config.classify_every) != 0:
            return
        try:
            crop = crop_vehicle(frame, track.bbox)
        except ValueError:
            return
        frame_h, frame_w = frame.shape[:2]
        features = extract_features(
            crop, track.bbox, (frame_w, frame_h), self.classifier.perspective
        )
        proba = self.classifier.predict_proba_features(features)[0]
        scores = track.meta.get("class_scores")
        scores = np.zeros(len(self.classifier.classes)) if scores is None else np.asarray(scores)
        scores = scores + proba
        track.meta["class_scores"] = scores
        track.meta["label"] = self.classifier.classes[int(scores.argmax())]
        track.meta["class_confidence"] = float(proba.max())

    def _label_for(self, track) -> str:
        if self.classifier is None:
            return "unclassified"
        scores = track.meta.get("class_scores")
        if scores is None:
            return "unclassified"
        return self.classifier.classes[int(np.asarray(scores).argmax())]

    # -- drawing ------------------------------------------------------------
    def _draw(
        self,
        frame: np.ndarray,
        tracks: Sequence,
        counter: LineCrossingCounter,
        line_y: float,
        frame_index: int,
    ) -> np.ndarray:
        out = frame.copy()
        height, width = out.shape[:2]
        cv2.line(out, (0, int(line_y)), (width, int(line_y)), (0, 220, 255), 1)
        if self.config.direction in ("down", "both"):
            cv2.arrowedLine(
                out,
                (width - 30, int(line_y) - 16),
                (width - 30, int(line_y) + 10),
                (0, 220, 255),
                1,
                tipLength=0.6,
            )
        if self.config.direction in ("up", "both"):
            cv2.arrowedLine(
                out,
                (width - 14, int(line_y) + 10),
                (width - 14, int(line_y) - 16),
                (0, 220, 255),
                1,
                tipLength=0.6,
            )

        for track in tracks:
            x, y, w, h = (int(round(v)) for v in track.bbox)
            label = str(track.meta.get("label", "unclassified"))
            color = CLASS_COLORS.get(label, CLASS_COLORS["unclassified"])
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)
            cv2.putText(out, f"{track.track_id}:{label[:3]}", (x, max(9, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
            for (_, cx, cy, _) in track.history[-self.config.trail_length:]:
                cv2.circle(out, (int(cx), int(cy)), 1, color, -1)

        by_class: Dict[str, int] = {name: 0 for name in CLASSES}
        for event in counter.events:
            if event.label in by_class:
                by_class[event.label] += 1
        lines = [f"counted {counter.total}"]
        lines += [f"{name}: {by_class[name]}" for name in CLASSES if by_class.get(name)]
        panel_h = 12 + 11 * len(lines)
        overlay = out.copy()
        cv2.rectangle(overlay, (4, 4), (4 + 118, 6 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (9, 16 + 11 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"frame {frame_index}", (9, height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    # -- main loop ----------------------------------------------------------
    def process(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        stills_dir: Optional[str] = None,
        still_frames: Sequence[int] = (),
        crossing_stills: int = 0,
    ) -> Dict[str, object]:
        """Process one video and return a summary dictionary.

        Raises ``FileNotFoundError`` if the file does not exist and ``IOError``
        if OpenCV cannot decode it.
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"video not found: {path}")
        if not path.is_file():
            raise IOError(f"not a file: {path}")

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise IOError(f"cannot open video: {path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        line_y = self._resolve_line(height or 1)
        self.tracker.set_frame_size(width or 0, height or 0)
        counter = LineCrossingCounter(
            line_y=line_y,
            direction=self.config.direction,
            margin_scale=self.config.margin_scale,
            min_margin=self.config.min_margin,
            stitch_window=self.config.stitch_window,
            stitch_distance=self.config.stitch_distance,
            extrapolate_frames=self.config.extrapolate_frames,
            extrapolate_min_speed=self.config.extrapolate_min_speed,
            extrapolate_min_hits=self.config.extrapolate_min_hits,
        )

        writer = None
        frames_read = 0
        frames_processed = 0
        still_paths: List[str] = []
        crossing_still_paths: List[str] = []
        if stills_dir:
            Path(stills_dir).mkdir(parents=True, exist_ok=True)
        wanted_stills = set(int(f) for f in still_frames)
        started = time.perf_counter()

        primed = False
        last_live: List = []
        last_frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames_read += 1
            frame_index = frames_read - 1
            if frame_index < self.config.skip_frames:
                continue
            if not primed:
                self.detector.prime(frame)
                primed = True
            if self.config.max_frames is not None and frames_processed >= self.config.max_frames:
                break

            detections = self.detector.detect(frame)
            if self.detector.is_warming_up():
                detections = []
            tracks = self.tracker.update(detections, frame_index=frame_index)
            active = [t for t in tracks if t.confirmed and t.time_since_update == 0]
            last_live = [t for t in tracks if t.confirmed]
            last_frame_index = frame_index

            for track in active:
                self._classify_track(frame, track, frame_index)

            events = counter.update(
                active,
                frame_index=frame_index,
                timestamp=frame_index / fps if fps else 0.0,
                retired=self.tracker.recently_retired,
            )
            for event in events:
                track = next((t for t in active if t.track_id == event.track_id), None)
                if track is None:
                    continue
                label = self._label_for(track)
                track.meta["label"] = label
                if label != event.label:
                    index = counter.events.index(event)
                    counter.events[index] = CrossingEvent(
                        track_id=event.track_id,
                        frame_index=event.frame_index,
                        timestamp=event.timestamp,
                        direction=event.direction,
                        centroid=event.centroid,
                        bbox=event.bbox,
                        label=label,
                    )

            annotated = self._draw(frame, active, counter, line_y, frame_index) if self.config.draw else frame

            if writer is None and output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(output_path), fourcc, fps, (frame.shape[1], frame.shape[0])
                )
                if not writer.isOpened():
                    writer.release()
                    writer = None
                    raise IOError(f"cannot open video writer for {output_path}")
            if writer is not None:
                writer.write(annotated)

            if stills_dir and frame_index in wanted_stills:
                target = Path(stills_dir) / f"frame_{frame_index:04d}.png"
                cv2.imwrite(str(target), annotated)
                still_paths.append(str(target))

            if stills_dir and crossing_stills:
                for event in events:
                    if len(crossing_still_paths) >= crossing_stills:
                        break
                    target = (
                        Path(stills_dir)
                        / f"crossing_track{event.track_id:03d}_frame{event.frame_index:04d}.png"
                    )
                    cv2.imwrite(str(target), annotated)
                    crossing_still_paths.append(str(target))

            frames_processed += 1

        capture.release()
        if writer is not None:
            writer.release()

        if frames_processed and self.config.extrapolate_frames:
            counter.finalize(
                last_live,
                frame_index=last_frame_index,
                timestamp=last_frame_index / fps if fps else 0.0,
            )

        if frames_processed == 0:
            raise IOError(f"no frames could be read from {path}")

        elapsed = time.perf_counter() - started
        by_class: Dict[str, int] = {name: 0 for name in CLASSES}
        for event in counter.events:
            if event.label in by_class:
                by_class[event.label] += 1
        unclassified = sum(1 for event in counter.events if event.label not in by_class)

        summary: Dict[str, object] = {
            "video": str(path),
            "output_video": str(output_path) if output_path else None,
            "width": width,
            "height": height,
            "fps": round(float(fps), 3),
            "frames_read": frames_read,
            "frames_processed": frames_processed,
            "duration_s": round(frames_processed / float(fps), 3) if fps else None,
            "line_y": line_y,
            "direction": self.config.direction,
            "total_crossings": counter.total,
            "by_class": by_class,
            "unclassified": unclassified,
            "by_direction": counter.counts_by_direction(),
            "events": [event.as_dict() for event in counter.events],
            "elapsed_s": round(elapsed, 3),
            "fps_processed": round(frames_processed / elapsed, 2) if elapsed > 0 else None,
            "stills": still_paths,
            "crossing_stills": crossing_still_paths,
        }
        return summary


def write_summary(summary: Dict[str, object], path: str) -> None:
    """Write a summary dictionary to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
