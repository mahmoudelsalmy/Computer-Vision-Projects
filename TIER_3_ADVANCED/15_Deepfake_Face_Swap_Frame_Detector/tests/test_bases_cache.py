"""The base-chip cache is plain arrays and never needs unpickling."""

from __future__ import annotations

import numpy as np
import pytest

from src.build_dataset import _read_cache


def write_cache(path, names_dtype):
    chips = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
    boxes = np.array([[0, 0, 3, 3], [1, 1, 2, 2]], dtype=np.int32)
    found = np.array([True, False])
    np.savez(path, chips=chips, boxes=boxes, found=found,
             names=np.asarray(["a.jpg", "b.jpg"], dtype=names_dtype))
    return chips, boxes, found


def test_plain_cache_round_trips(tmp_path):
    cache = tmp_path / "bases_cache.npz"
    chips, boxes, found = write_cache(cache, str)

    loaded = _read_cache(str(cache))

    assert loaded is not None
    loaded_chips, names, box_map = loaded
    np.testing.assert_array_equal(loaded_chips, chips)
    assert names == ["a.jpg", "b.jpg"]
    assert box_map[0] == ((0, 0, 3, 3), True)
    assert box_map[1] == ((1, 1, 2, 2), bool(found[1]))


def test_cache_holds_no_python_objects(tmp_path):
    cache = tmp_path / "bases_cache.npz"
    write_cache(cache, str)

    with np.load(cache, allow_pickle=False) as data:
        assert data["names"].dtype.kind == "U"


def test_legacy_object_cache_is_ignored(tmp_path):
    """An object-array cache from an older build is rebuilt, not unpickled."""
    cache = tmp_path / "bases_cache.npz"
    write_cache(cache, object)

    assert _read_cache(str(cache)) is None


def test_missing_cache_returns_none(tmp_path):
    assert _read_cache(str(tmp_path / "absent.npz")) is None
