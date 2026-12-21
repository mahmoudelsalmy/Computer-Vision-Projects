"""Tests for bay ROI validation and loading."""

import json

import numpy as np
import pytest

from parking_occupancy.rois import BayRoi, RoiError, load_rois, rois_from_polygons, save_rois


def test_bay_roi_reports_area_and_centroid():
    roi = BayRoi("bay_001", [(0, 0), (10, 0), (10, 20), (0, 20)])
    assert roi.area == pytest.approx(200.0)
    assert roi.centroid == pytest.approx((5.0, 10.0))


def test_mask_covers_the_polygon_interior():
    roi = BayRoi("bay_001", [(0, 0), (10, 0), (10, 10), (0, 10)])
    mask = roi.mask((40, 40))
    assert mask.shape == (40, 40)
    assert mask[5, 5]
    assert not mask[20, 20]


def test_invalid_polygon_with_two_points_is_rejected():
    with pytest.raises(RoiError, match="at least 3 points"):
        BayRoi("bay_bad", [(0, 0), (10, 10)])


def test_degenerate_polygon_is_rejected():
    with pytest.raises(RoiError, match="area"):
        BayRoi("bay_flat", [(0, 0), (10, 0), (20, 0)])


def test_non_finite_polygon_is_rejected():
    with pytest.raises(RoiError, match="non-finite"):
        BayRoi("bay_nan", [(0, 0), (float("nan"), 0), (10, 10)])


def test_polygon_outside_the_frame_is_rejected():
    roi = BayRoi("bay_far", [(500, 500), (520, 500), (520, 520)])
    with pytest.raises(RoiError, match="outside"):
        roi.mask((100, 100))


def test_load_rois_accepts_objects_and_legacy_point_lists(tmp_path):
    path = tmp_path / "rois.json"
    path.write_text(json.dumps([
        {"bay_id": "left", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]},
        [[20, 20], [30, 20], [30, 30], [20, 30]],
    ]))
    rois = load_rois(path)
    assert [roi.bay_id for roi in rois] == ["left", "bay_2"]


def test_load_rois_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "rois.json"
    path.write_text(json.dumps([
        {"bay_id": "dup", "polygon": [[0, 0], [30, 0], [30, 30], [0, 30]]},
        {"bay_id": "dup", "polygon": [[40, 40], [70, 40], [70, 70], [40, 70]]},
    ]))
    with pytest.raises(RoiError, match="duplicate"):
        load_rois(path)


def test_load_rois_reports_a_missing_file(tmp_path):
    with pytest.raises(RoiError, match="not found"):
        load_rois(tmp_path / "absent.json")


def test_save_and_load_round_trip(tmp_path):
    rois = rois_from_polygons([[(0, 0), (10, 0), (10, 10), (0, 10)],
                              [(20, 20), (40, 20), (40, 40), (20, 40)]])
    path = save_rois(tmp_path / "out" / "rois.json", rois)
    loaded = load_rois(path)
    assert [roi.bay_id for roi in loaded] == ["bay_1", "bay_2"]
    assert np.allclose(loaded[1].polygon, rois[1].polygon)
