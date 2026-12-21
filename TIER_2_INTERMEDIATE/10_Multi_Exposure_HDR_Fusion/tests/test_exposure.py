"""Exposure metadata: parsing, EXIF reading and the refusal to invent times."""

import numpy as np
import pytest
from PIL import Image

from hdr_fusion.exposure import (
    ExposureError,
    MissingExposureMetadataError,
    parse_exposure,
    read_exif_exposure,
    read_exif_iso,
    resolve_exposures,
)
from hdr_fusion.synthetic import write_jpeg_with_exif


def write_plain_jpeg(path, size=(24, 32)):
    """A JPEG with no EXIF at all."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").save(str(path), quality=92)
    return path


def write_shutter_speed_jpeg(path, apex_value, size=(24, 32)):
    """A JPEG carrying only ShutterSpeedValue (tag 37377), as some tools do."""
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    exif = Image.Exif()
    exif.get_ifd(0x8769)[37377] = (int(round(apex_value * 1000)), 1000)
    image.save(str(path), exif=exif, quality=92)
    return path


class TestParseExposure:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("1/500", 0.002),
            ("1/1000", 0.001),
            ("0.004", 0.004),
            ("2.5", 2.5),
            ("1/500s", 0.002),
            (0.008, 0.008),
            (4, 4.0),
            ((1, 250), 0.004),
            ([3, 2], 1.5),
        ],
    )
    def test_accepts_fractions_decimals_and_pairs(self, value, expected):
        assert parse_exposure(value) == pytest.approx(expected)

    @pytest.mark.parametrize("value", ["", "abc", "1/0", 0, -1, -0.5, (1, 0), float("nan"), float("inf")])
    def test_rejects_non_durations(self, value):
        with pytest.raises(ExposureError):
            parse_exposure(value)


class TestExifReading:
    def test_reads_exposure_time_from_the_exif_sub_ifd(self, tmp_path):
        path = tmp_path / "sub.jpg"
        write_jpeg_with_exif(path, np.zeros((24, 32, 3), dtype=np.uint8), 1.0 / 800.0)
        assert read_exif_exposure(path) == pytest.approx(1.0 / 800.0, rel=1e-4)

    def test_reads_exposure_time_from_the_primary_ifd(self, tmp_path):
        path = tmp_path / "primary.jpg"
        write_jpeg_with_exif(
            path, np.zeros((24, 32, 3), dtype=np.uint8), 1.0 / 60.0, sub_ifd=False
        )
        assert read_exif_exposure(path) == pytest.approx(1.0 / 60.0, rel=1e-4)

    def test_reads_iso(self, tmp_path):
        path = tmp_path / "iso.jpg"
        write_jpeg_with_exif(path, np.zeros((24, 32, 3), dtype=np.uint8), 0.01, iso=400)
        assert read_exif_iso(path) == 400

    def test_falls_back_to_shutter_speed_value(self, tmp_path):
        path = write_shutter_speed_jpeg(tmp_path / "apex.jpg", 8.0)
        assert read_exif_exposure(path) == pytest.approx(2.0 ** -8.0, rel=1e-3)

    def test_returns_none_without_exif(self, tmp_path):
        path = write_plain_jpeg(tmp_path / "plain.jpg")
        assert read_exif_exposure(path) is None
        assert read_exif_iso(path) is None

    def test_returns_none_for_a_file_that_is_not_an_image(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_text("not an image")
        assert read_exif_exposure(path) is None


class TestResolveExposures:
    def test_uses_exif_when_every_frame_has_it(self, tmp_path):
        times = [1.0 / 1000.0, 1.0 / 250.0, 1.0 / 60.0]
        paths = []
        for index, exposure in enumerate(times):
            path = tmp_path / f"frame{index}.jpg"
            write_jpeg_with_exif(path, np.zeros((16, 16, 3), dtype=np.uint8), exposure)
            paths.append(path)

        bracket = resolve_exposures(paths)
        assert bracket.times == pytest.approx(times, rel=1e-4)
        assert set(bracket.sources) == {"exif"}
        assert bracket.count == 3
        assert bracket.ev_span == pytest.approx(np.log2(1000.0 / 60.0), rel=1e-3)

    def test_explicit_times_override_exif(self, tmp_path):
        path = tmp_path / "frame.jpg"
        write_jpeg_with_exif(path, np.zeros((16, 16, 3), dtype=np.uint8), 0.5)
        bracket = resolve_exposures([path, path], explicit=["1/100", "1/50"])
        assert bracket.times == pytest.approx([0.01, 0.02])
        assert set(bracket.sources) == {"explicit"}

    def test_refuses_when_every_frame_lacks_exif(self, tmp_path):
        paths = [write_plain_jpeg(tmp_path / f"p{index}.jpg") for index in range(3)]
        with pytest.raises(MissingExposureMetadataError) as error:
            resolve_exposures(paths)
        assert len(error.value.missing) == 3
        assert "ExposureTime" in str(error.value)
        assert "--exposures" in str(error.value)

    def test_refuses_a_partial_bracket(self, tmp_path):
        with_exif = tmp_path / "with.jpg"
        write_jpeg_with_exif(with_exif, np.zeros((16, 16, 3), dtype=np.uint8), 0.01)
        without = write_plain_jpeg(tmp_path / "without.jpg")
        with pytest.raises(MissingExposureMetadataError) as error:
            resolve_exposures([with_exif, without, with_exif])
        assert error.value.missing == [str(without)]

    def test_requires_one_time_per_image(self, tmp_path):
        paths = [write_plain_jpeg(tmp_path / f"q{index}.jpg") for index in range(3)]
        with pytest.raises(ExposureError):
            resolve_exposures(paths, explicit=["1/100", "1/50"])

    def test_rejects_duplicate_times(self, tmp_path):
        paths = [write_plain_jpeg(tmp_path / f"r{index}.jpg") for index in range(2)]
        with pytest.raises(ExposureError, match="share the exposure time"):
            resolve_exposures(paths, explicit=["1/100", "1/100"])

    def test_rejects_a_single_frame(self, tmp_path):
        path = write_plain_jpeg(tmp_path / "one.jpg")
        with pytest.raises(ExposureError):
            resolve_exposures([path], explicit=["1/100"])
