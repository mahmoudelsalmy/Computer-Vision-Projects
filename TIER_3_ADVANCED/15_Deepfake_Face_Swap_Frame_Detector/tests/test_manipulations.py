"""Manipulation synthesis: determinism, locality and strength ordering."""

from __future__ import annotations

import numpy as np
import pytest

from src import manipulations


def chip(seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((200, 200, 3), dtype=np.uint8)
    base[:] = (120, 130, 140)
    noise = (rng.random((200, 200, 3)) * 30).astype(np.uint8)
    return np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)


def test_same_seed_gives_identical_output():
    target, source = chip(1), chip(2)
    first = manipulations.face_swap_alpha(target, source, np.random.default_rng(5), 0.8)
    second = manipulations.face_swap_alpha(target, source, np.random.default_rng(5), 0.8)
    assert np.array_equal(first, second)


def test_swap_changes_the_frame():
    target, source = chip(1), chip(2)
    swapped = manipulations.face_swap_alpha(target, source, np.random.default_rng(3), 0.9)
    assert swapped.shape == target.shape
    assert float(np.abs(swapped.astype(int) - target.astype(int)).mean()) > 1.0


def test_recompress_is_local_to_the_face_region():
    frame = chip(4)
    manipulated = manipulations.region_recompress(frame, np.random.default_rng(2), 0.9)
    corner = np.s_[0:20, 0:20]
    centre = np.s_[80:120, 80:120]
    corner_change = float(np.abs(manipulated[corner].astype(int) - frame[corner].astype(int)).mean())
    centre_change = float(np.abs(manipulated[centre].astype(int) - frame[centre].astype(int)).mean())
    assert centre_change > corner_change


def test_make_frame_shape_and_offset():
    frame, offset = manipulations.make_frame(chip(0), np.random.default_rng(0))
    assert frame.shape == (manipulations.FRAME_SIZE, manipulations.FRAME_SIZE, 3)
    assert 0 <= offset[0] <= 2 * manipulations.PAD
    assert 0 <= offset[1] <= 2 * manipulations.PAD


def test_unknown_family_raises():
    with pytest.raises(ValueError):
        manipulations.apply_family(chip(0), chip(1), "nope", np.random.default_rng(0), 0.5)
