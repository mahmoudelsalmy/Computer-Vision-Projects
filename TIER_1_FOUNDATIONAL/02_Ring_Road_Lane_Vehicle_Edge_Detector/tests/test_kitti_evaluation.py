"""Regression tests for the KITTI vehicle-orientation evaluation protocol."""

import math

from evaluate_kitti_road import choose_vehicle_threshold, is_rear_facing


def label_with_yaw(degrees):
    return {"yaw": math.radians(degrees)}


def test_vehicle_threshold_selection_uses_best_f1_and_higher_threshold_tie_break():
    rows = [{"threshold": 0.25, "f1": 0.70}, {"threshold": 0.40, "f1": 0.82},
            {"threshold": 0.50, "f1": 0.82}, {"threshold": 0.60, "f1": 0.78}]
    assert choose_vehicle_threshold(rows)["threshold"] == 0.50


def test_vehicle_threshold_selection_rejects_empty_sweeps():
    import pytest
    with pytest.raises(ValueError):
        choose_vehicle_threshold([])


def test_rear_facing_subset_is_centered_on_ninety_degrees():
    assert is_rear_facing(label_with_yaw(90))
    assert is_rear_facing(label_with_yaw(-90))
    assert is_rear_facing(label_with_yaw(70))
    assert is_rear_facing(label_with_yaw(110))


def test_side_facing_subset_is_not_mislabeled_as_rear_facing():
    assert not is_rear_facing(label_with_yaw(0))
    assert not is_rear_facing(label_with_yaw(25))
    assert not is_rear_facing(label_with_yaw(180))
