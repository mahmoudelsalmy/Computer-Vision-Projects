"""End-to-end pipeline tests, including the tilt correction claim."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from conftest import draw_rectangle_mm, marker_image, metric_canvas, tilted_scene
from src import calibration as calibration_module
from src import pipeline, segmentation


def test_pipeline_measures_a_known_square_in_a_tilted_photo():
    image, truth = tilted_scene(tilt_deg=40.0, azimuth_deg=25.0, square_mm=60.0)
    calibration = calibration_module.calibrate_from_image(image)
    result = pipeline.analyze(image, calibration)
    assert len(result.measurements) == 1
    item = result.measurements[0]
    assert item.width_mm == pytest.approx(truth["square_side_mm"], abs=2.0)
    assert item.height_mm == pytest.approx(truth["square_side_mm"], abs=2.0)


def test_plane_homography_beats_a_scalar_scale_under_tilt():
    image, truth = tilted_scene(tilt_deg=45.0, azimuth_deg=10.0, square_mm=60.0)
    calibration = calibration_module.calibrate_from_image(image)

    rectified = pipeline.analyze(image, calibration)
    homography_error = abs(rectified.measurements[0].width_mm - truth["square_side_mm"])

    scalar = segmentation.segment(image, px_per_mm=1.0 / calibration.mm_per_px)
    scalar_measurements = pipeline.measurement_module.measure_items(
        scalar.contours, px_per_mm=1.0 / calibration.mm_per_px
    )
    sizes = [max(item.width_mm, item.height_mm) for item in scalar_measurements]
    scalar_error = min(abs(size - truth["square_side_mm"]) for size in sizes)

    assert homography_error < 2.0
    assert scalar_error > homography_error


def test_analysis_result_is_serialisable():
    image, _ = tilted_scene(tilt_deg=15.0)
    calibration = calibration_module.calibrate_from_image(image)
    payload = pipeline.analyze(image, calibration).as_dict()
    assert payload["calibration"]["marker_type"] == "aruco"
    assert payload["px_per_mm"] > 0
    assert payload["item_count"] == len(payload["measurements"])
    assert set(payload["measurements"][0]) >= {"width_mm", "height_mm", "centroid_mm"}


def test_annotation_has_the_same_size_as_the_input():
    image, _ = tilted_scene(tilt_deg=15.0)
    calibration = calibration_module.calibrate_from_image(image)
    result = pipeline.analyze(image, calibration)
    annotated = pipeline.annotate(image, result)
    assert annotated.shape == image.shape
    assert not np.array_equal(annotated, image)


def test_empty_image_is_rejected_by_the_pipeline():
    calibration = calibration_module.calibrate_from_image(marker_image())
    with pytest.raises(ValueError):
        pipeline.analyze(np.zeros((0, 0, 3), np.uint8), calibration)


def test_marker_is_never_measured_as_produce():
    # A marker drawn in a produce-like colour must still be excluded.
    canvas = metric_canvas(px_per_mm=4.0)
    draw_rectangle_mm(canvas, (60.0, 60.0), 50.0, 50.0, colour_bgr=(30, 200, 235), px_per_mm=4.0)
    calibration = calibration_module.calibrate_manual(
        [[140, 140], [340, 140], [340, 340], [140, 340]], 50.0, canvas.shape
    )
    result = pipeline.analyze(canvas, calibration)
    assert len(result.measurements) == 0


def test_no_produce_found_is_reported_as_an_empty_list():
    image = marker_image()
    calibration = calibration_module.calibrate_from_image(image)
    result = pipeline.analyze(image, calibration)
    assert result.measurements == []
    assert result.segmentation.count == 0


def test_saved_artifacts_are_written(tmp_path):
    from src import cli

    image, _ = tilted_scene(tilt_deg=20.0)
    path = tmp_path / "scene.png"
    cv2.imwrite(str(path), image)
    exit_code = cli.main([str(path), "--out-dir", str(tmp_path / "out"), "--quiet"])
    assert exit_code == cli.EXIT_OK
    for name in ("rectified.png", "mask.png", "annotated.png", "measurements.json"):
        assert (tmp_path / "out" / name).exists()
