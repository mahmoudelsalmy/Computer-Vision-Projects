"""Measurement and segmentation tests on synthetic metric images."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import draw_ellipse_mm, draw_rectangle_mm, metric_canvas
from src import measurement as measurement_module
from src import segmentation as segmentation_module

PX_PER_MM = 4.0


def measure_canvas(canvas, **kwargs):
    result = segmentation_module.segment(canvas, px_per_mm=PX_PER_MM, **kwargs)
    return measurement_module.measure_items(result.contours, px_per_mm=PX_PER_MM), result


def test_rectangle_of_known_size_is_measured():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 60.0, 40.0, px_per_mm=PX_PER_MM)
    measurements, result = measure_canvas(canvas)
    assert result.count == 1
    item = measurements[0]
    assert item.width_mm == pytest.approx(60.0, abs=0.6)
    assert item.height_mm == pytest.approx(40.0, abs=0.6)
    assert item.area_mm2 == pytest.approx(2400.0, rel=0.03)


def test_rotated_rectangle_keeps_its_dimensions():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 70.0, 45.0, angle_deg=30.0, px_per_mm=PX_PER_MM)
    measurements, _ = measure_canvas(canvas)
    assert measurements[0].width_mm == pytest.approx(70.0, abs=0.6)
    assert measurements[0].height_mm == pytest.approx(45.0, abs=0.6)


def test_multiple_items_are_measured_separately():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_ellipse_mm(canvas, (60.0, 50.0), 50.0, 40.0, px_per_mm=PX_PER_MM)
    draw_ellipse_mm(canvas, (140.0, 50.0), 60.0, 30.0, px_per_mm=PX_PER_MM)
    draw_ellipse_mm(canvas, (100.0, 110.0), 40.0, 40.0, px_per_mm=PX_PER_MM)
    measurements, result = measure_canvas(canvas)
    assert result.count == 3
    expected = sorted([(50.0, 40.0), (60.0, 30.0), (40.0, 40.0)])
    observed = sorted([(m.width_mm, m.height_mm) for m in measurements])
    assert np.allclose(observed, expected, atol=1.0)


def test_touching_items_are_split():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_ellipse_mm(canvas, (75.0, 75.0), 60.0, 45.0, px_per_mm=PX_PER_MM)
    draw_ellipse_mm(canvas, (130.0, 75.0), 60.0, 45.0, px_per_mm=PX_PER_MM)
    measurements, result = measure_canvas(canvas, split_touching=True)
    assert result.count == 2
    for item in measurements:
        assert 45.0 <= item.width_mm <= 75.0


def test_no_produce_returns_no_measurements():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    measurements, result = measure_canvas(canvas)
    assert result.count == 0
    assert measurements == []


def test_small_specks_are_ignored():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 60.0, 40.0, px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (20.0, 20.0), 4.0, 4.0, px_per_mm=PX_PER_MM)
    measurements, _ = measure_canvas(canvas)
    assert len(measurements) == 1
    assert measurements[0].width_mm == pytest.approx(60.0, abs=0.6)


def test_unknown_colour_profile_is_rejected():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    with pytest.raises(segmentation_module.SegmentationError):
        segmentation_module.segment(canvas, px_per_mm=PX_PER_MM, colors=("turquoise",))


def test_empty_colour_list_is_rejected():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    with pytest.raises(segmentation_module.SegmentationError):
        segmentation_module.segment(canvas, px_per_mm=PX_PER_MM, colors=())


def test_empty_image_is_rejected():
    with pytest.raises(segmentation_module.SegmentationError):
        segmentation_module.segment(np.zeros((0, 0, 3), np.uint8), px_per_mm=PX_PER_MM)


def test_contour_with_too_few_points_is_rejected():
    with pytest.raises(ValueError):
        measurement_module.measure_contour(np.array([[0.0, 0.0], [10.0, 0.0]]), 4.0)


def test_measurement_offsets_by_plane_origin():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 40.0, 30.0, px_per_mm=PX_PER_MM)
    result = segmentation_module.segment(canvas, px_per_mm=PX_PER_MM)
    shifted = measurement_module.measure_items(
        result.contours, px_per_mm=PX_PER_MM, origin_mm=(10.0, -5.0)
    )
    assert shifted[0].centroid_mm[0] == pytest.approx(110.0, abs=1.0)
    assert shifted[0].centroid_mm[1] == pytest.approx(70.0, abs=1.0)


def test_exclusion_mask_removes_an_item():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 40.0, 30.0, px_per_mm=PX_PER_MM)
    exclude = np.zeros(canvas.shape[:2], np.uint8)
    exclude[:, :] = 255
    measurements, result = measure_canvas(canvas, exclude_mask=exclude)
    assert result.count == 0


def test_measurement_json_roundtrip():
    canvas = metric_canvas(px_per_mm=PX_PER_MM)
    draw_rectangle_mm(canvas, (100.0, 75.0), 60.0, 40.0, px_per_mm=PX_PER_MM)
    measurements, _ = measure_canvas(canvas)
    payload = measurements[0].as_dict()
    assert payload["width_mm"] == pytest.approx(60.0, abs=0.6)
    assert len(payload["box_corners_mm"]) == 4
