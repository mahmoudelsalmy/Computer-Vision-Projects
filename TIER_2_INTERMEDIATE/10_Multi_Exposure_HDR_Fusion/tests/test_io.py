"""Image loading, size checks and the colour transfer functions."""

import numpy as np
import pytest
from PIL import Image

from hdr_fusion.io import (
    ImageLoadError,
    ImageSizeMismatchError,
    codes_to_linear,
    linear_to_codes,
    linear_to_srgb,
    load_image,
    load_images,
    luminance,
    save_image,
    srgb_to_linear,
)


def write_png(path, width=20, height=12, seed=0):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").save(str(path))
    return pixels


class TestLoading:
    def test_loads_png_as_rgb_with_the_original_values(self, tmp_path):
        expected = write_png(tmp_path / "frame.png")
        loaded = load_image(tmp_path / "frame.png")
        assert loaded.dtype == np.uint8
        assert loaded.shape == expected.shape
        assert np.array_equal(loaded, expected)

    def test_loads_jpeg(self, tmp_path):
        rng = np.random.default_rng(2)
        pixels = rng.integers(0, 255, size=(16, 24, 3), dtype=np.uint8)
        Image.fromarray(pixels, mode="RGB").save(str(tmp_path / "frame.jpg"), quality=95)
        loaded = load_image(tmp_path / "frame.jpg")
        assert loaded.shape == (16, 24, 3)

    def test_missing_file_is_reported(self, tmp_path):
        with pytest.raises(ImageLoadError, match="does not exist"):
            load_image(tmp_path / "nope.png")

    def test_empty_file_is_reported(self, tmp_path):
        path = tmp_path / "empty.png"
        path.write_bytes(b"")
        with pytest.raises(ImageLoadError, match="empty"):
            load_image(path)

    def test_text_file_is_reported_as_undecodable(self, tmp_path):
        path = tmp_path / "notes.png"
        path.write_text("this is not an image")
        with pytest.raises(ImageLoadError):
            load_image(path)

    def test_no_inputs_is_reported(self):
        with pytest.raises(ImageLoadError):
            load_images([])

    def test_mismatched_sizes_are_rejected(self, tmp_path):
        write_png(tmp_path / "small.png", width=20, height=12)
        write_png(tmp_path / "large.png", width=40, height=12)
        with pytest.raises(ImageSizeMismatchError) as error:
            load_images([tmp_path / "small.png", tmp_path / "large.png"])
        assert error.value.sizes == [(12, 20), (12, 40)]
        assert "same pixel size" in str(error.value)

    def test_matching_sizes_load(self, tmp_path):
        write_png(tmp_path / "a.png", width=20, height=12)
        write_png(tmp_path / "b.png", width=20, height=12, seed=1)
        frames = load_images([tmp_path / "a.png", tmp_path / "b.png"])
        assert len(frames) == 2


class TestTransferFunctions:
    def test_srgb_roundtrip(self):
        values = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        assert np.allclose(linear_to_srgb(srgb_to_linear(values)), values, atol=1e-5)

    def test_srgb_matches_known_anchors(self):
        # sRGB code 0.5 encodes a linear value of about 0.2140.
        assert float(srgb_to_linear(np.array([0.5], dtype=np.float32))[0]) == pytest.approx(
            0.2140, abs=2e-3
        )
        assert float(linear_to_srgb(np.array([0.2140], dtype=np.float32))[0]) == pytest.approx(
            0.5, abs=2e-3
        )

    def test_code_conversions_roundtrip(self):
        codes = np.array([[[0, 32, 128], [200, 255, 7]]], dtype=np.uint8)
        assert np.array_equal(linear_to_codes(codes_to_linear(codes)), codes)

    def test_linear_values_are_monotonic_in_code(self):
        codes = np.arange(0, 256, dtype=np.uint8).reshape(1, 256, 1).repeat(3, axis=2)
        linear = codes_to_linear(codes)
        assert np.all(np.diff(linear[0, :, 0]) > 0)

    def test_luminance_of_white_is_one(self):
        white = np.ones((4, 4, 3), dtype=np.float32)
        assert float(luminance(white).mean()) == pytest.approx(1.0)

    def test_luminance_of_primaries(self):
        red = np.zeros((1, 1, 3), dtype=np.float32)
        red[..., 0] = 1.0
        assert float(luminance(red)[0, 0]) == pytest.approx(0.2126)


class TestSaving:
    def test_writes_a_png(self, tmp_path):
        image = np.zeros((10, 12, 3), dtype=np.uint8)
        image[..., 0] = 200
        path = tmp_path / "out.png"
        save_image(path, image)
        assert path.exists()
        assert np.array_equal(load_image(path), image)

    def test_creates_missing_directories(self, tmp_path):
        path = tmp_path / "nested" / "deeper" / "out.jpg"
        save_image(path, np.full((8, 8, 3), 128, dtype=np.uint8))
        assert path.exists()

    def test_writes_a_radiance_map_as_hdr(self, tmp_path):
        import cv2

        radiance = np.full((8, 8, 3), 4.5, dtype=np.float32)
        path = tmp_path / "radiance.hdr"
        save_image(path, radiance)
        loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert loaded is not None
        assert loaded.dtype == np.float32
        assert float(loaded.mean()) == pytest.approx(4.5, rel=1e-2)

    def test_refuses_a_float_array_without_an_hdr_name(self, tmp_path):
        with pytest.raises(ImageLoadError):
            save_image(tmp_path / "bad.png", np.ones((8, 8, 3), dtype=np.float32))
