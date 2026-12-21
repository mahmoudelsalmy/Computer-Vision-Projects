"""Tests for the colour-filter-array geometry."""

import numpy as np
import pytest

import cfa


def test_every_pattern_tile_holds_one_red_one_blue_and_two_greens():
    for name in cfa.PATTERNS:
        tile = cfa.pattern_tile(name)
        assert tile.shape == (2, 2)
        counts = {index: int(np.count_nonzero(tile == index)) for index in range(3)}
        assert counts == {0: 1, 1: 2, 2: 1}, name


def test_pattern_name_is_case_insensitive_and_stripped():
    assert cfa.validate_pattern(" rggb ") == "RGGB"
    assert cfa.validate_pattern("bggr") == "BGGR"


def test_unknown_pattern_is_rejected():
    with pytest.raises(ValueError) as error:
        cfa.validate_pattern("RGBG")
    assert "RGGB" in str(error.value)


def test_non_string_pattern_is_rejected():
    with pytest.raises(ValueError):
        cfa.validate_pattern(None)


@pytest.mark.parametrize("pattern", cfa.PATTERNS)
def test_channel_masks_partition_every_photosite(pattern):
    masks = cfa.channel_masks(pattern, (8, 10))
    assert masks.shape == (3, 8, 10)
    assert masks.dtype == bool
    assert np.all(masks.sum(axis=0) == 1)


@pytest.mark.parametrize("pattern", cfa.PATTERNS)
def test_mosaic_round_trip_on_a_known_image(pattern):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(12, 16, 3)).astype(np.uint8)
    raw = cfa.mosaic(image, pattern)

    assert raw.shape == image.shape[:2]
    assert raw.dtype == np.uint8
    site = cfa.channel_map(pattern, raw.shape)
    rows, columns = np.indices(raw.shape)
    expected = image[rows, columns, site]
    assert np.array_equal(raw, expected)


def test_mosaic_requires_a_colour_image():
    with pytest.raises(ValueError):
        cfa.mosaic(np.zeros((8, 8), dtype=np.uint8), "RGGB")


def test_odd_dimensions_are_rejected():
    with pytest.raises(ValueError) as error:
        cfa.mosaic(np.zeros((7, 8, 3), dtype=np.uint8), "RGGB")
    assert "even" in str(error.value)


def test_channel_map_matches_the_declared_tile():
    tile = cfa.pattern_tile("GBRG")
    site = cfa.channel_map("GBRG", (4, 6))
    assert np.array_equal(site[:2, :2], tile)
    assert np.array_equal(site[2:4, 2:4], tile)


def test_sampling_density_reports_the_bayer_ratio():
    density = cfa.sampling_density("RGGB")
    assert density == {"R": 0.25, "G": 0.5, "B": 0.25}


def test_to_rgb_stack_leaves_unmeasured_sites_at_zero():
    raw = np.arange(16, dtype=np.float32).reshape(4, 4)
    stack = cfa.to_rgb_stack(raw, "RGGB")
    assert stack.shape == (4, 4, 3)
    measured = stack.sum(axis=2)
    assert np.array_equal(measured, raw)
