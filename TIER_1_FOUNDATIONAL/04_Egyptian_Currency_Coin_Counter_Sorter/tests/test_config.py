"""Configuration loading and validation, and scale calibration."""

from __future__ import annotations

import json

import pytest

from coin_counter.calibration import (
    diameter_mm,
    mm_per_pixel_from_reference,
    mm_per_pixel_from_references,
)
from coin_counter.config import ConfigError, load_denominations, parse_denominations


def test_shipped_configuration_loads(config_path):
    denominations = load_denominations(config_path)
    assert set(denominations) == {
        "5piastres",
        "10piastres",
        "25piastres",
        "50piastres",
        "1pound",
    }
    assert denominations["25piastres"].diameter_mm == 21.0
    assert denominations["50piastres"].diameter_mm == 23.0
    assert denominations["1pound"].diameter_mm == 25.0
    assert denominations["1pound"].value == 1.0


def test_metadata_keys_are_ignored(config_path):
    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert "_meta" in data
    assert "_meta" not in parse_denominations(data)


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_denominations(tmp_path / "coin_sizes.json")


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "coin_sizes.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_denominations(path)


def test_root_must_be_object():
    with pytest.raises(ConfigError):
        parse_denominations([{"value": 1, "diameter_mm": 25}])


def test_missing_diameter_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"1pound": {"value": 1.0}})


def test_missing_value_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"1pound": {"diameter_mm": 25.0}})


def test_non_numeric_diameter_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"1pound": {"value": 1.0, "diameter_mm": "25 mm"}})


def test_negative_diameter_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"1pound": {"value": 1.0, "diameter_mm": -25.0}})


def test_negative_tolerance_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"1pound": {"value": 1.0, "diameter_mm": 25.0, "tolerance_mm": -1}})


def test_empty_configuration_raises():
    with pytest.raises(ConfigError):
        parse_denominations({"_meta": {"description": "nothing here"}})


def test_overlapping_tolerances_are_rejected():
    with pytest.raises(ConfigError):
        parse_denominations(
            {
                "a": {"value": 0.25, "diameter_mm": 21.0, "tolerance_mm": 1.5},
                "b": {"value": 0.5, "diameter_mm": 23.0, "tolerance_mm": 1.5},
            }
        )


def test_duplicate_diameters_are_rejected():
    with pytest.raises(ConfigError):
        parse_denominations(
            {
                "a": {"value": 0.5, "diameter_mm": 25.0, "tolerance_mm": 0.5},
                "b": {"value": 1.0, "diameter_mm": 25.0, "tolerance_mm": 0.5},
            }
        )


def test_default_tolerance_is_applied():
    denominations = parse_denominations({"a": {"value": 1.0, "diameter_mm": 25.0}})
    assert denominations["a"].tolerance_mm == pytest.approx(0.9)


def test_scale_from_reference_object():
    assert mm_per_pixel_from_reference(100.0, 25.0) == pytest.approx(0.25)


def test_scale_rejects_non_positive_reference():
    with pytest.raises(ValueError):
        mm_per_pixel_from_reference(0.0, 25.0)
    with pytest.raises(ValueError):
        mm_per_pixel_from_reference(100.0, 0.0)


def test_scale_from_several_references():
    assert mm_per_pixel_from_references([(100.0, 25.0), (92.0, 23.0)]) == pytest.approx(0.25, abs=1e-3)


def test_least_squares_ignores_a_single_bad_reference():
    clean = mm_per_pixel_from_reference(100.0, 25.0)
    noisy = mm_per_pixel_from_references([(100.0, 25.0), (100.0, 25.0), (60.0, 25.0)])
    assert abs(noisy - clean) < 0.05


def test_reference_list_must_not_be_empty():
    with pytest.raises(ValueError):
        mm_per_pixel_from_references([])


def test_diameter_conversion():
    assert diameter_mm(50, 0.25) == pytest.approx(25.0)
    assert diameter_mm(0, 0.25) == 0.0


def test_diameter_conversion_rejects_bad_scale():
    with pytest.raises(ValueError):
        diameter_mm(50, 0.0)
    with pytest.raises(ValueError):
        diameter_mm(-1, 0.25)
