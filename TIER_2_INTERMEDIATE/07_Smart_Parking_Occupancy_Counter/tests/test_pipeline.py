"""End-to-end tests of the pipeline, the timeline writer and the CLI."""

import csv
import json

import cv2
import numpy as np
import pytest

from parking_occupancy.classify import ThresholdClassifier
from parking_occupancy.features import FEATURE_NAMES, FrameContext
from parking_occupancy.pipeline import OccupancyPipeline
from parking_occupancy.rois import BayRoi
from parking_occupancy.scoring import LinearScoreModel
from parking_occupancy.smoothing import HysteresisVoteSmoother
from parking_occupancy.timeline import CSV_COLUMNS, TimelineRecorder
from parking_occupancy import cli

from synthetic import EMPTY_BAY, OCCUPIED_BAY, make_frame, make_sequence


def build_detector():
    rows, labels = [], []
    for index in range(6):
        for occupied in (False, True):
            frame = make_frame(occupied=occupied, empty=not occupied, seed=index)
            context = FrameContext(frame)
            for polygon, is_occupied in ((OCCUPIED_BAY, occupied), (EMPTY_BAY, not occupied)):
                rows.append(context.features(BayRoi("bay", polygon)).as_vector(FEATURE_NAMES))
                labels.append(int(is_occupied))
    model = LinearScoreModel.fit(rows, labels)
    classifier = ThresholdClassifier.calibrate([model.score(_Row(row)) for row in rows], labels)
    return model, classifier


class _Row:
    def __init__(self, values):
        for name, value in zip(FEATURE_NAMES, values):
            setattr(self, name, float(value))

    def as_vector(self, names=FEATURE_NAMES):
        return [float(getattr(self, name)) for name in names]


def build_pipeline():
    model, classifier = build_detector()
    rois = [BayRoi("occupied_bay", OCCUPIED_BAY), BayRoi("empty_bay", EMPTY_BAY)]
    smoother = HysteresisVoteSmoother(classifier, window=3, min_votes=2,
                                      hysteresis=0.1, strong_margin=0.5)
    return OccupancyPipeline(rois, model, classifier, smoother), rois


def test_pipeline_classifies_a_steady_frame_correctly():
    pipeline, rois = build_pipeline()
    states = [pipeline.process(make_frame(occupied=True, empty=True, seed=index), frame_index=index)
              for index in range(4)]
    final = {observation.bay_id: observation.smoothed_occupied
             for observation in states[-1].observations}
    assert final == {"occupied_bay": True, "empty_bay": False}
    assert states[-1].occupied_count == 1
    assert states[-1].occupancy_rate == pytest.approx(0.5)


def test_pipeline_tracks_a_real_state_change_after_smoothing():
    pipeline, _ = build_pipeline()
    states = [pipeline.process(frame, frame_index=index)
              for index, frame in enumerate(make_sequence([False, False, False, True, True, True]))]
    occupied = [frame.observations[0].smoothed_occupied for frame in states]
    assert occupied[:3] == [False, False, False]
    assert occupied[-1] is True


def test_timeline_recorder_writes_csv_and_json(tmp_path):
    pipeline, _ = build_pipeline()
    recorder = TimelineRecorder()
    for index, frame in enumerate(make_sequence([False, True, True])):
        recorder.add(pipeline.process(frame, timestamp_s=index * 300.0, frame_index=index))
    csv_path = recorder.write_csv(tmp_path / "timeline.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 3 * 2
    json_path = recorder.write_json(tmp_path / "timeline.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["frames"] == 3
    assert payload["summary"]["bays"] == 2


def write_frames(directory, count=3):
    directory.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(make_sequence([True] * count)):
        cv2.imwrite(str(directory / f"frame_{index:03d}.jpg"), frame)
    return directory


def write_rois(path):
    path.write_text(json.dumps([
        {"bay_id": "occupied_bay", "polygon": OCCUPIED_BAY},
        {"bay_id": "empty_bay", "polygon": EMPTY_BAY},
    ]))
    return path


def test_cli_runs_on_an_image_folder_and_writes_a_timeline(tmp_path):
    frames_dir = write_frames(tmp_path / "frames")
    rois = write_rois(tmp_path / "rois.json")
    model, classifier = build_detector()
    from parking_occupancy.scoring import save_detector
    model_path = save_detector(tmp_path / "model.json", model, classifier)
    timeline = tmp_path / "out" / "timeline.csv"
    code = cli.main([
        "--frames-dir", str(frames_dir),
        "--rois", str(rois),
        "--model", str(model_path),
        "--out-timeline", str(timeline),
        "--quiet",
    ])
    assert code == 0
    rows = list(csv.DictReader(timeline.open(encoding="utf-8")))
    assert len(rows) == 3 * 2


def test_cli_reports_an_unreadable_video(tmp_path):
    rois = write_rois(tmp_path / "rois.json")
    model, classifier = build_detector()
    from parking_occupancy.scoring import save_detector
    model_path = save_detector(tmp_path / "model.json", model, classifier)
    code = cli.main(["--video", str(tmp_path / "missing.mp4"), "--rois", str(rois),
                     "--model", str(model_path), "--quiet"])
    assert code == 2


def test_cli_reports_an_empty_frames_directory(tmp_path):
    (tmp_path / "frames").mkdir()
    rois = write_rois(tmp_path / "rois.json")
    model, classifier = build_detector()
    from parking_occupancy.scoring import save_detector
    model_path = save_detector(tmp_path / "model.json", model, classifier)
    code = cli.main(["--frames-dir", str(tmp_path / "frames"), "--rois", str(rois),
                     "--model", str(model_path), "--quiet"])
    assert code == 2


def test_cli_reports_an_unreadable_frame(tmp_path):
    frames_dir = write_frames(tmp_path / "frames")
    (frames_dir / "frame_999.jpg").write_text("not an image")
    rois = write_rois(tmp_path / "rois.json")
    model, classifier = build_detector()
    from parking_occupancy.scoring import save_detector
    model_path = save_detector(tmp_path / "model.json", model, classifier)
    code = cli.main(["--frames-dir", str(frames_dir), "--rois", str(rois),
                     "--model", str(model_path), "--quiet"])
    assert code == 2


def test_cli_reports_an_invalid_roi_file(tmp_path):
    frames_dir = write_frames(tmp_path / "frames")
    rois = tmp_path / "rois.json"
    rois.write_text(json.dumps([[[0, 0], [5, 5]]]))
    code = cli.main(["--frames-dir", str(frames_dir), "--rois", str(rois), "--quiet"])
    assert code == 2
