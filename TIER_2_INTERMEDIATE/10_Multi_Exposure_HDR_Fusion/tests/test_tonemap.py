"""Tone mapping: output range, parameter behaviour and validation."""

import numpy as np
import pytest

from hdr_fusion.io import luminance
from hdr_fusion.tonemap import TONE_MAPPERS, describe, tone_map, tone_map_float


def make_radiance(height=24, width=32, seed=5):
    rng = np.random.default_rng(seed)
    base = np.exp(rng.uniform(np.log(0.01), np.log(2000.0), size=(height, width, 1)))
    return (base * np.array([1.0, 0.95, 0.85])[None, None, :]).astype(np.float32)


@pytest.mark.parametrize("method", TONE_MAPPERS)
class TestOutputContract:
    def test_returns_uint8_in_range(self, method):
        output = tone_map(make_radiance(), method=method)
        assert output.dtype == np.uint8
        assert output.shape == (24, 32, 3)
        assert output.min() >= 0 and output.max() <= 255

    def test_float_variant_stays_in_unit_interval(self, method):
        output = tone_map_float(make_radiance(), method=method)
        assert output.dtype == np.float32
        assert output.min() >= 0.0 and output.max() <= 1.0
        assert np.all(np.isfinite(output))

    def test_black_input_maps_to_black(self, method):
        output = tone_map(np.zeros((8, 8, 3), dtype=np.float32), method=method)
        assert output.max() == 0


class TestReinhard:
    def test_global_scale_does_not_change_the_result(self):
        # The key is applied relative to the geometric mean, so a radiance map in
        # different units tone maps to the same image.
        radiance = make_radiance()
        reference = tone_map(radiance, method="reinhard")
        scaled = tone_map(radiance * 37.0, method="reinhard")
        assert np.abs(reference.astype(int) - scaled.astype(int)).max() <= 1

    def test_key_lifts_the_midtones(self):
        radiance = make_radiance()
        low = tone_map(radiance, method="reinhard", key=0.09)
        high = tone_map(radiance, method="reinhard", key=0.36)
        assert luminance(high).mean() > luminance(low).mean()

    def test_is_monotonic_in_radiance(self):
        values = np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float32)
        radiance = np.repeat(values[None, :, None], 3, axis=2).astype(np.float32)
        output = luminance(tone_map(radiance, method="reinhard"))
        assert np.all(np.diff(output[0]) >= 0)

    def test_white_point_controls_where_white_lands(self):
        radiance = make_radiance()
        tight = tone_map(radiance, method="reinhard", white=1.0)
        loose = tone_map(radiance, method="reinhard", white=1000.0)
        assert luminance(tight).mean() > luminance(loose).mean()

    def test_explicit_white_overrides_the_percentile(self):
        radiance = make_radiance()
        explicit = tone_map(radiance, method="reinhard", white=5.0)
        same = tone_map(radiance, method="reinhard", white=5.0, white_percentile=10.0)
        assert np.array_equal(explicit, same)


class TestParameters:
    def test_gamma_controls_the_encoding(self):
        radiance = make_radiance()
        low = tone_map(radiance, method="linear", gamma=1.0)
        high = tone_map(radiance, method="linear", gamma=2.6)
        assert luminance(high).mean() > luminance(low).mean()

    def test_saturation_zero_produces_grey(self):
        output = tone_map(make_radiance(), method="reinhard", saturation=0.0)
        assert np.allclose(output[:, :, 0], output[:, :, 1], atol=1)
        assert np.allclose(output[:, :, 1], output[:, :, 2], atol=1)

    def test_log_bias_lifts_shadows(self):
        radiance = make_radiance()
        low = tone_map(radiance, method="log", bias=1.0)
        high = tone_map(radiance, method="log", bias=20.0)
        assert luminance(high).mean() > luminance(low).mean()

    def test_linear_mapper_clips_like_a_camera(self):
        radiance = np.full((8, 8, 3), 100.0, dtype=np.float32)
        radiance[0, 0] = 1.0
        output = tone_map(radiance, method="linear", white_percentile=99.9)
        assert output.max() == 255

    def test_describe_reports_the_parameters_that_matter(self):
        params = describe("reinhard", key=0.2, white=None, white_percentile=99.5, gamma=2.2)
        assert params["tonemap"] == "reinhard"
        assert params["key"] == pytest.approx(0.2)
        assert params["white"] is None
        assert "bias" not in params
        assert describe("log")["bias"] > 0


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"method": "nope"},
            {"key": 0.0},
            {"key": -1.0},
            {"white": 0.0},
            {"white_percentile": 120.0},
            {"saturation": -1.0},
            {"gamma": 0.0},
            {"bias": 0.0},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            tone_map(make_radiance(), **kwargs)

    def test_rejects_a_non_rgb_map(self):
        with pytest.raises(ValueError):
            tone_map(np.zeros((8, 8), dtype=np.float32))

    def test_rejects_non_finite_radiance(self):
        radiance = make_radiance()
        radiance[0, 0, 0] = np.nan
        with pytest.raises(ValueError):
            tone_map(radiance)
