"""Tests for the SmartDoc 2015 real-data helpers.

Every test builds its own data: no test needs a downloaded frame or the 1.0 GB
archive. The archive is exercised through a small local tar.gz that reproduces
its layout.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import smartdoc  # noqa: E402
from evaluate_real import score_frame, summarise  # noqa: E402

METADATA_HEADER = (
    "bg_name,bg_id,model_name,model_id,modeltype_name,modeltype_id,model_subid,"
    "image_path,frame_index,model_width,model_height,"
    "tl_x,tl_y,bl_x,bl_y,br_x,br_y,tr_x,tr_y\n"
)


def metadata_row(background="background01", model="datasheet001",
                 model_type="datasheet", index=10,
                 corners=((100.0, 60.0), (300.0, 70.0), (295.0, 400.0), (95.0, 390.0))) -> str:
    """One CSV row; corners are given as tl, tr, br, bl."""
    tl, tr, br, bl = corners
    return (
        f"{background},0,{model},0,{model_type},0,0,"
        f"{background}/{model}/frame_{index:04d}.jpeg,{index},2100.0,2970.0,"
        f"{tl[0]},{tl[1]},{bl[0]},{bl[1]},{br[0]},{br[1]},{tr[0]},{tr[1]}\n"
    )


def frame_image(width=640, height=480) -> np.ndarray:
    """A white page on a dark surface, with the corners used by the metadata row."""
    canvas = np.full((height, width, 3), 30, dtype=np.uint8)
    page = np.array([[100, 60], [300, 70], [295, 400], [95, 390]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, page, (245, 245, 245))
    for offset in range(5):
        cv2.putText(canvas, "SMARTDOC FRAME", (120, 140 + offset * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1)
    return canvas


def encode(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpeg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buffer.tobytes()


def build_archive(path: Path, rows: str, images: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in images.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        metadata = gzip.compress(rows.encode("utf-8"))
        info = tarfile.TarInfo(smartdoc.METADATA_MEMBER)
        info.size = len(metadata)
        archive.addfile(info, io.BytesIO(metadata))
    return path


def test_parse_metadata_orders_corners_top_left_first():
    rows = METADATA_HEADER + metadata_row()
    records = smartdoc.parse_metadata(rows.encode("utf-8"))
    assert len(records) == 1
    record = records[0]
    assert record["background"] == "background01"
    assert record["model"] == "datasheet001"
    assert record["model_type"] == "datasheet"
    assert record["frame_index"] == 10
    corners = np.asarray(record["corners"])
    assert corners.shape == (4, 2)
    assert np.allclose(corners[0], [100.0, 60.0])   # top-left
    assert np.allclose(corners[1], [300.0, 70.0])   # top-right
    assert np.allclose(corners[2], [295.0, 400.0])  # bottom-right
    assert np.allclose(corners[3], [95.0, 390.0])   # bottom-left


def test_parse_metadata_reads_gzip_and_rejects_bad_input():
    payload = gzip.compress((METADATA_HEADER + metadata_row()).encode("utf-8"))
    assert len(smartdoc.parse_metadata(payload)) == 1
    with pytest.raises(ValueError):
        smartdoc.parse_metadata(b"")
    with pytest.raises(ValueError):
        smartdoc.parse_metadata(b"bg_name,image_path\nbackground01,x.jpeg\n")


def test_frame_path_parts_accepts_clip_frames_only():
    assert smartdoc.frame_path_parts("background01/tax001/frame_0123.jpeg") == (
        "background01", "tax001", 123)
    assert smartdoc.frame_path_parts("metadata.csv.gz") is None
    assert smartdoc.frame_path_parts("background01/tax001/frame_0123.png") is None
    assert smartdoc.frame_path_parts("background01/tax001/frame_12a3.jpeg") is None
    assert smartdoc.frame_path_parts("a/b/c/d.jpeg") is None


def test_is_candidate_respects_stride_and_clip_selection():
    assert smartdoc.is_candidate("background01/datasheet001/frame_0020.jpeg", stride=20)
    assert not smartdoc.is_candidate("background01/datasheet001/frame_0021.jpeg", stride=20)
    assert not smartdoc.is_candidate("background01/datasheet002/frame_0020.jpeg", stride=20)
    assert not smartdoc.is_candidate("background09/datasheet001/frame_0020.jpeg", stride=20)
    with pytest.raises(ValueError):
        smartdoc.is_candidate("background01/datasheet001/frame_0020.jpeg", stride=0)


def test_quad_fully_visible_requires_every_corner_inside_the_frame():
    inside = np.float32([[10, 10], [100, 12], [98, 90], [12, 88]])
    assert smartdoc.quad_fully_visible(inside, 200, 120, margin=2.0)
    outside = np.float32([[10, 10], [100, 12], [98, 90], [12, 130]])
    assert not smartdoc.quad_fully_visible(outside, 200, 120, margin=2.0)
    touching = np.float32([[1, 10], [100, 12], [98, 90], [12, 88]])
    assert not smartdoc.quad_fully_visible(touching, 200, 120, margin=2.0)
    with pytest.raises(ValueError):
        smartdoc.quad_fully_visible(inside, 0, 120)


def test_evenly_spaced_indices_covers_the_range_without_repeats():
    assert smartdoc.evenly_spaced_indices(0, 5) == []
    assert smartdoc.evenly_spaced_indices(3, 5) == [0, 1, 2]
    picked = smartdoc.evenly_spaced_indices(10, 5)
    assert picked == sorted(set(picked))
    assert len(picked) == 5
    assert picked[0] == 0 and picked[-1] == 9
    assert smartdoc.evenly_spaced_indices(10, 1) == [5]


def test_select_frames_skips_invisible_pages_and_spreads_the_rest():
    rows = METADATA_HEADER
    for index in range(0, 100, 10):
        rows += metadata_row(index=index)
    # The last frame has a corner outside the 640 x 480 frame.
    rows += metadata_row(index=90,
                         corners=((100.0, 60.0), (300.0, 70.0), (295.0, 400.0), (95.0, 500.0)))
    records = smartdoc.parse_metadata(rows.encode("utf-8"))
    sizes = {str(record["image_path"]): (640, 480) for record in records}
    selected = smartdoc.select_frames(records, sizes, frames_per_clip=4)
    assert len(selected) == 4
    indices = [int(record["frame_index"]) for record in selected]
    assert indices == [0, 30, 60, 90]
    # The frame whose page leaves the image is never selected.
    assert all(smartdoc.quad_fully_visible(record["corners"], 640, 480)
               for record in selected)


def test_select_frames_groups_by_clip():
    rows = METADATA_HEADER
    rows += metadata_row(background="background01", model="datasheet001", index=10)
    rows += metadata_row(background="background01", model="tax001",
                         model_type="tax", index=10)
    rows += metadata_row(background="background02", model="datasheet001", index=10)
    records = smartdoc.parse_metadata(rows.encode("utf-8"))
    sizes = {str(record["image_path"]): (640, 480) for record in records}
    selected = smartdoc.select_frames(records, sizes, frames_per_clip=2)
    clips = {(record["background"], record["model"]) for record in selected}
    assert clips == {("background01", "datasheet001"), ("background01", "tax001"),
                     ("background02", "datasheet001")}


def test_hashing_reader_reports_the_sha256_of_what_it_read():
    payload = b"smartdoc" * 100
    reader = smartdoc.HashingReader(io.BytesIO(payload))
    assert reader.read(10) == payload[:10]
    assert reader.read() == payload[10:]
    assert reader.hexdigest() == hashlib.sha256(payload).hexdigest()
    assert reader.bytes_read == len(payload)


def test_fetch_published_checksum_reads_a_local_checksum_file(tmp_path):
    digest = "a" * 64
    path = tmp_path / "sha256.chksum"
    path.write_text(f"{digest}  frames.tar.gz\n", encoding="utf-8")
    assert smartdoc.fetch_published_checksum(path.as_uri()) == digest


def test_stream_subset_keeps_the_selected_frames_and_writes_the_manifest(tmp_path):
    image = encode(frame_image())
    images = {
        "background01/datasheet001/frame_0010.jpeg": image,
        "background01/datasheet001/frame_0020.jpeg": image,
        "background01/datasheet001/frame_0030.jpeg": image,
        "background01/datasheet001/frame_0011.jpeg": image,  # off-stride, never read
    }
    rows = METADATA_HEADER
    for index in (10, 11, 20, 30):
        rows += metadata_row(index=index)
    archive = build_archive(tmp_path / "frames.tar.gz", rows, images)

    out = tmp_path / "out"
    manifest = smartdoc.stream_subset(archive, out, frames_per_clip=2, stride=10,
                                      candidates_per_clip=3)

    assert manifest["licence"] == smartdoc.LICENCE
    assert manifest["licence_url"] == smartdoc.LICENCE_URL
    assert manifest["attribution"] == smartdoc.ATTRIBUTION
    assert manifest["selection"]["frames_per_clip"] == 2
    paths = [frame["image_path"] for frame in manifest["frames"]]
    assert paths == ["background01/datasheet001/frame_0010.jpeg",
                     "background01/datasheet001/frame_0030.jpeg"]
    assert manifest["frames"][0]["width"] == 640
    assert manifest["frames"][0]["height"] == 480
    assert len(np.asarray(manifest["frames"][0]["corners"])) == 4

    written = sorted(path.name for path in (out / "frames").rglob("*.jpeg"))
    assert written == ["frame_0010.jpeg", "frame_0030.jpeg"]
    stored = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert stored["dataset"] == smartdoc.DATASET_TITLE
    assert len(stored["frames"]) == 2


def test_stream_subset_rejects_a_checksum_mismatch(tmp_path):
    image = encode(frame_image())
    archive = build_archive(tmp_path / "frames.tar.gz", METADATA_HEADER + metadata_row(),
                            {"background01/datasheet001/frame_0010.jpeg": image})
    with pytest.raises(smartdoc.ChecksumError):
        smartdoc.stream_subset(archive, tmp_path / "out", frames_per_clip=1, stride=10,
                               expected_sha256="0" * 64)


def test_load_manifest_returns_corners_as_arrays(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "frames": [{"image_path": "background01/datasheet001/frame_0010.jpeg",
                    "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
        "selection": {"frames_per_clip": 1},
    }), encoding="utf-8")
    manifest = smartdoc.load_manifest(path)
    assert np.asarray(manifest["frames"][0]["corners"]).shape == (4, 2)
    with pytest.raises(FileNotFoundError):
        smartdoc.load_manifest(tmp_path / "missing.json")


def test_score_frame_matches_the_annotated_corners_of_a_clean_page():
    image = frame_image()
    truth = np.float32([[100, 60], [300, 70], [295, 400], [95, 390]])
    scored = score_frame(image, truth)
    assert scored["detected"] is True
    assert scored["iou"] > 0.95
    assert scored["corner_error_px"] < 3.0
    assert scored["display_corners"] is not None


def test_score_frame_reports_no_detection_on_a_blank_frame():
    blank = np.full((240, 320, 3), 127, dtype=np.uint8)
    truth = np.float32([[20, 20], [300, 20], [300, 220], [20, 220]])
    scored = score_frame(blank, truth)
    assert scored["detected"] is False
    assert scored["corner_error_px"] is None


def test_summarise_reports_detection_and_success_rates():
    rows = [
        {"detected": True, "iou": 0.9, "corner_error_px": 2.0, "runtime_ms": 10.0,
         "background": "background01", "model_type": "datasheet", "page_area_fraction": 0.2},
        {"detected": True, "iou": 0.2, "corner_error_px": 40.0, "runtime_ms": 12.0,
         "background": "background01", "model_type": "datasheet", "page_area_fraction": 0.2},
        {"detected": False, "iou": 0.0, "corner_error_px": None, "runtime_ms": 11.0,
         "background": "background02", "model_type": "tax", "page_area_fraction": 0.02},
    ]
    metrics = summarise(rows)
    assert metrics["frames"] == 3
    assert metrics["detection_rate"] == pytest.approx(2 / 3)
    assert metrics["success_rate"] == pytest.approx(1 / 3)
    assert metrics["mean_corner_error_px"] == pytest.approx(2.0)
    assert metrics["failures"]["no_detection"] == 1
    assert metrics["failures"]["low_iou"] == 1
    assert metrics["failures"]["no_detection_below_area_floor"] == 1
    assert set(metrics["by_background"]) == {"background01", "background02"}
