"""Denomination assignment, including the tolerance boundary."""

from __future__ import annotations

import pytest

from coin_counter.assignment import assign_denomination
from coin_counter.config import Denomination

DENOMINATIONS = {
    "25piastres": Denomination("25piastres", 0.25, 21.0, 0.9),
    "50piastres": Denomination("50piastres", 0.5, 23.0, 0.9),
    "1pound": Denomination("1pound", 1.0, 25.0, 0.9),
}


def test_exact_diameter_matches():
    result = assign_denomination(23.0, DENOMINATIONS)
    assert result.accepted
    assert result.label == "50piastres"
    assert result.value == 0.5
    assert result.error_mm == 0.0


def test_nearest_denomination_wins():
    assert assign_denomination(24.4, DENOMINATIONS).label == "1pound"
    assert assign_denomination(21.6, DENOMINATIONS).label == "25piastres"


def test_error_is_reported():
    result = assign_denomination(24.2, DENOMINATIONS)
    assert result.error_mm == pytest.approx(0.8)


def test_tolerance_boundary_is_inclusive():
    result = assign_denomination(23.9, DENOMINATIONS)
    assert result.error_mm == pytest.approx(0.9)
    assert result.accepted
    assert result.label == "50piastres"


def test_just_outside_tolerance_is_unassigned():
    result = assign_denomination(24.05, DENOMINATIONS)
    assert not result.accepted
    assert result.label is None
    assert result.value == 0.0
    assert result.error_mm == pytest.approx(0.95)


def test_far_outside_tolerance_is_unassigned():
    result = assign_denomination(32.0, DENOMINATIONS)
    assert not result.accepted
    assert result.label is None
    assert result.value == 0.0


def test_tie_is_broken_by_value():
    # 22.0 mm sits exactly between 21 and 23 mm; the lower face value wins.
    wide = {
        "25piastres": Denomination("25piastres", 0.25, 21.0, 1.5),
        "50piastres": Denomination("50piastres", 0.5, 23.0, 1.5),
    }
    result = assign_denomination(22.0, wide)
    assert result.label == "25piastres"
    assert result.accepted
    assert result.error_mm == pytest.approx(1.0)


def test_zero_tolerance_rejects_any_deviation():
    strict = {"1pound": Denomination("1pound", 1.0, 25.0, 0.0)}
    assert assign_denomination(25.0, strict).accepted
    assert not assign_denomination(25.01, strict).accepted


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        assign_denomination(23.0, {})
    with pytest.raises(ValueError):
        assign_denomination(0.0, DENOMINATIONS)
    with pytest.raises(ValueError):
        assign_denomination(-21.0, DENOMINATIONS)

@pytest.mark.parametrize("measured_mm", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_measurements_are_rejected(measured_mm):
    with pytest.raises(ValueError, match="finite and positive"):
        assign_denomination(measured_mm, DENOMINATIONS)
