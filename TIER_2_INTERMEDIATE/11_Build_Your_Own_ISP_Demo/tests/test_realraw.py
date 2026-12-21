"""Tests for the real-RAW path.

Nothing here needs a RAW file or ``rawpy``: the helpers that convert what a RAW
container reports into what the pipeline needs are pure functions, and they are
the part that can silently be wrong. The decoding itself is exercised by running
``python src/cli.py real`` on a real file, which is documented in the README.
"""

from __future__ import annotations

import numpy as np
import pytest

import cfa
import evaluate_real
import metrics
import realraw
import stages
import synth


# --------------------------------------------------------------------------- #
# CFA pattern naming
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "pattern, expected",
    [
        ([[0, 1], [3, 2]], "RGGB"),
        ([[2, 1], [1, 0]], "BGGR"),
        ([[1, 0], [2, 1]], "GRBG"),
        ([[1, 2], [0, 1]], "GBRG"),
    ],
)
def test_pattern_name_reads_libraw_channel_numbers(pattern, expected):
    assert realraw.pattern_name(pattern) == expected


def test_pattern_name_rolls_with_an_odd_margin():
    """A visible area that starts on an odd row shifts the CFA phase by one."""
    assert realraw.pattern_name([[0, 1], [3, 2]], top_margin=1) == "GBRG"
    assert realraw.pattern_name([[0, 1], [3, 2]], left_margin=1) == "GRBG"
    assert realraw.pattern_name([[0, 1], [3, 2]], top_margin=2, left_margin=4) == "RGGB"


def test_pattern_name_rejects_a_non_bayer_sensor():
    with pytest.raises(realraw.RawReadError):
        realraw.pattern_name(np.zeros((6, 6), dtype=np.int8))


def test_pattern_name_rejects_an_unknown_channel_index():
    with pytest.raises(realraw.RawReadError):
        realraw.pattern_name([[0, 7], [3, 2]])


# --------------------------------------------------------------------------- #
# Metadata conversion
# --------------------------------------------------------------------------- #
def test_as_shot_gains_are_anchored_on_green():
    gains = realraw.as_shot_gains([1896.0, 1024.0, 1626.0, 1024.0])
    assert gains[1] == pytest.approx(1.0)
    assert gains[0] == pytest.approx(1896.0 / 1024.0)
    assert gains[2] == pytest.approx(1626.0 / 1024.0)


def test_as_shot_gains_reject_unusable_values():
    with pytest.raises(realraw.RawReadError):
        realraw.as_shot_gains([1000.0, 0.0, 1000.0])
    with pytest.raises(realraw.RawReadError):
        realraw.as_shot_gains([1000.0])


def test_camera_to_srgb_composes_the_file_matrix_with_the_srgb_primaries():
    camera_to_xyz = np.array(
        [[0.95, -0.28, -0.12], [-0.42, 1.20, 0.25], [-0.05, 0.18, 0.60], [0.0, 0.0, 0.0]]
    )
    matrix = realraw.camera_to_srgb(camera_to_xyz)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, realraw.XYZ_TO_SRGB @ camera_to_xyz[:3, :], atol=1e-6)


def test_camera_to_srgb_rejects_an_unexpected_shape():
    with pytest.raises(realraw.RawReadError):
        realraw.camera_to_srgb(np.eye(5))


def test_file_digest_matches_hashlib(tmp_path):
    import hashlib

    path = tmp_path / "sample.bin"
    payload = b"raw sample" * 1000
    path.write_bytes(payload)
    assert realraw.file_digest(path, chunk=64) == hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# The crop
# --------------------------------------------------------------------------- #
def _fake_raw(height=64, width=64, pattern="RGGB") -> realraw.RealRaw:
    mosaic = np.arange(height * width, dtype=np.uint16).reshape(height, width)
    return realraw.RealRaw(
        path=realraw.Path("fake.cr3"),
        make="",
        model="",
        mosaic=mosaic,
        pattern=pattern,
        black_level=512,
        white_level=16383,
        as_shot_gains=np.array([1.8, 1.0, 1.5], dtype=np.float32),
        camera_to_srgb=np.eye(3, dtype=np.float32),
        sha256="0" * 64,
        byte_size=123,
        _black_levels=(512, 512, 512, 512),
    )


def test_crop_is_centred_and_even_aligned_by_default():
    raw = _fake_raw(64, 64)
    crop = raw.crop(32, 40)
    assert crop.shape == (32, 40)
    assert crop[0, 0] == raw.mosaic[16, 12]


def test_crop_forces_even_offsets_so_the_pattern_still_holds():
    raw = _fake_raw(64, 64)
    crop = raw.crop(16, 16, top=3, left=5)
    assert crop[0, 0] == raw.mosaic[2, 4]


def test_crop_rejects_an_odd_size_and_an_out_of_frame_window():
    raw = _fake_raw(64, 64)
    with pytest.raises(ValueError):
        raw.crop(15, 16)
    with pytest.raises(ValueError):
        raw.crop(16, 16, top=60, left=0)
    with pytest.raises(ValueError):
        raw.crop(128, 128)


def test_bit_depth_follows_the_white_level():
    assert _fake_raw().bit_depth == 14


def test_load_reports_a_missing_file_before_it_needs_rawpy(tmp_path):
    with pytest.raises(FileNotFoundError):
        realraw.load(tmp_path / "absent.cr3")


def test_load_rejects_a_file_that_is_not_a_raw_container(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"\x89PNG\r\n")
    with pytest.raises(ValueError):
        realraw.load(path)


# --------------------------------------------------------------------------- #
# Measurements that the real-data run depends on
# --------------------------------------------------------------------------- #
def test_cfa_site_error_is_zero_for_a_perfect_reconstruction():
    scene = synth.make_ground_truth(64, 64, seed=5)
    mosaic = cfa.mosaic(scene, "RGGB").astype(np.float32) / 255.0
    reconstructed = stages.demosaic(mosaic, "RGGB", "bilinear")
    error = evaluate_real.cfa_site_error(reconstructed, mosaic, "RGGB", span=255.0)
    assert error["max_abs_error_dn"] == pytest.approx(0.0, abs=1e-6)
    assert error["max_abs_error_interior_dn"] == pytest.approx(0.0, abs=1e-6)


def test_cfa_site_error_notices_a_shifted_reconstruction():
    mosaic = np.full((32, 32), 0.5, dtype=np.float32)
    shifted = np.zeros((32, 32, 3), dtype=np.float32)
    shifted[1:, :, :] = 0.25
    error = evaluate_real.cfa_site_error(shifted, mosaic, "RGGB", span=100.0)
    assert error["max_abs_error_dn"] > 0.0


def test_busiest_window_finds_the_detailed_patch():
    image = np.zeros((200, 260, 3), dtype=np.uint8)
    image[120:180, 30:120] = 255
    window = evaluate_real.busiest_window(image, 60, 60, step=10)
    assert abs(window["top"] - 120) <= 20
    assert abs(window["left"] - 30) <= 20


def test_detail_and_noise_separates_a_flat_field_from_a_checkerboard():
    flat = np.full((128, 128, 3), 128, dtype=np.uint8)
    # 8-pixel squares: a one-pixel checkerboard has a symmetric neighbourhood, so
    # its Laplacian is zero everywhere and it is not a useful contrast case.
    rows, columns = np.indices((128, 128)) // 8
    checker = (rows + columns) % 2
    board = np.dstack([(checker * 255).astype(np.uint8)] * 3)
    flat_stats = evaluate_real.detail_and_noise(flat)
    board_stats = evaluate_real.detail_and_noise(board)
    assert flat_stats["acutance"] < board_stats["acutance"]
    assert flat_stats["chroma_noise"] <= board_stats["chroma_noise"]


def test_align_exposure_recovers_a_known_scale():
    reference = np.full((8, 8, 3), 0.5, dtype=np.float32)
    image = reference / 4.0
    aligned, scale = metrics.align_exposure(image, reference)
    assert scale == pytest.approx(4.0, rel=1e-5)
    assert np.allclose(aligned, reference, atol=1e-6)


def test_align_exposure_rejects_a_shape_mismatch():
    with pytest.raises(ValueError):
        metrics.align_exposure(np.zeros((4, 4, 3)), np.zeros((4, 5, 3)))
