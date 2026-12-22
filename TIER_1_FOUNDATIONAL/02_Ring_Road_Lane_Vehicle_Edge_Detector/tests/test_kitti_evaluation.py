"""Regression tests for the KITTI vehicle-orientation evaluation protocol."""

import math

from evaluate_kitti_road import is_rear_facing


def label_with_yaw(degrees):
    return {"yaw": math.radians(degrees)}


def test_rear_facing_subset_is_centered_on_ninety_degrees():
    assert is_rear_facing(label_with_yaw(90))
    assert is_rear_facing(label_with_yaw(-90))
    assert is_rear_facing(label_with_yaw(70))
    assert is_rear_facing(label_with_yaw(110))


def test_side_facing_subset_is_not_mislabeled_as_rear_facing():
    assert not is_rear_facing(label_with_yaw(0))
    assert not is_rear_facing(label_with_yaw(25))
    assert not is_rear_facing(label_with_yaw(180))
