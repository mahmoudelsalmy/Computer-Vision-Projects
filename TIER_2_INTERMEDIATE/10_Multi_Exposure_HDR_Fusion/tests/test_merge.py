"""Radiometric merge on a synthetic bracket whose response and times are known."""

import numpy as np
import pytest

from hdr_fusion.baseline import invented_exposure_times
from hdr_fusion.io import luminance
from hdr_fusion.merge import debevec_weight, merge_bracket
from hdr_fusion.metrics import log_error_stats
from hdr_fusion.synthetic import render_bracket

TIMES = np.array([1.0 / 2000.0, 1.0 / 250.0, 1.0 / 30.0])


def make_radiance(height=40, width=56, seed=3):
    """A radiance map spanning about four decades, with no noise."""
    rng = np.random.default_rng(seed)
    base = np.exp(rng.uniform(np.log(0.05), np.log(500.0), size=(height, width)))
    tint = np.array([1.0, 0.92, 0.80])
    return (base[:, :, None] * tint[None, None, :]).astype(np.float32)


def relative_error_stops(estimate, reference):
    return log_error_stats(luminance(estimate), luminance(reference))["log_rmse"]


class TestWeights:
    def test_mid_range_codes_are_trusted(self):
        assert debevec_weight(np.array([0.5], dtype=np.float32))[0] == pytest.approx(1.0, abs=1e-6)

    def test_saturated_and_crushed_codes_are_rejected(self):
        weights = debevec_weight(np.array([0.0, 0.01, 0.99, 1.0], dtype=np.float32))
        assert np.all(weights == 0.0)

    def test_weight_decreases_towards_the_ends(self):
        z = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float32)
        weights = debevec_weight(z)
        assert weights[2] > weights[1] > weights[0]
        assert weights[2] > weights[3] > weights[4]


class TestMergeRecoversRadiance:
    def test_recovered_radiance_matches_ground_truth(self):
        radiance = make_radiance()
        frames = render_bracket(radiance, TIMES, noise=False)
        merged = merge_bracket(frames, TIMES)
        assert relative_error_stops(merged.radiance, radiance) < 0.02
        # A few pixels are darker than the longest exposure can record, so they
        # have no usable frame at all; that is reported, not hidden.
        assert merged.fallback_fraction < 0.05

    def test_wrong_exposure_times_make_the_merge_worse(self):
        radiance = make_radiance()
        frames = render_bracket(radiance, TIMES, noise=False)
        good = merge_bracket(frames, TIMES)
        bad = merge_bracket(frames, invented_exposure_times(3))
        assert relative_error_stops(good.radiance, radiance) < 0.05
        assert relative_error_stops(bad.radiance, radiance) > 0.5

    def test_a_saturated_pixel_is_taken_from_the_darker_frame(self):
        # One bright patch: saturated in the two longer exposures, clean in the shortest.
        radiance = np.full((16, 16, 3), 0.5, dtype=np.float32)
        radiance[4:12, 4:12, :] = 900.0
        frames = render_bracket(radiance, TIMES, noise=False)
        assert frames[1][8, 8].max() == 255
        assert frames[2][8, 8].max() == 255
        assert frames[0][8, 8].max() < 255
        merged = merge_bracket(frames, TIMES)
        patch = float(luminance(merged.radiance[4:12, 4:12]).mean())
        background = float(luminance(merged.radiance[0:2, 0:2]).mean())
        assert patch / background == pytest.approx(900.0 / 0.5, rel=0.05)

    def test_pixels_beyond_every_frame_fall_back_and_are_reported(self):
        # 1e5 is above what the shortest exposure can hold, so no frame is usable.
        radiance = np.full((16, 16, 3), 1.0, dtype=np.float32)
        radiance[:, :4, :] = 1.0e5
        frames = render_bracket(radiance, TIMES, noise=False)
        merged = merge_bracket(frames, TIMES)
        assert merged.fallback_fraction > 0.0
        assert merged.fallback_fraction == pytest.approx(0.25, abs=0.02)

    def test_two_frames_are_enough(self):
        radiance = make_radiance()
        times = np.array([1.0 / 1000.0, 1.0 / 60.0])
        frames = render_bracket(radiance, times, noise=False)
        merged = merge_bracket(frames, times)
        assert relative_error_stops(merged.radiance, radiance) < 0.05

    def test_weight_share_sums_to_one(self):
        frames = render_bracket(make_radiance(), TIMES, noise=False)
        merged = merge_bracket(frames, TIMES)
        assert sum(merged.weight_share) == pytest.approx(1.0, rel=1e-6)
        assert len(merged.weight_share) == 3


class TestMergeValidation:
    def test_rejects_a_single_frame(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            merge_bracket([frame], [0.01])

    def test_rejects_mismatched_shapes(self):
        frames = [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((9, 8, 3), dtype=np.uint8)]
        with pytest.raises(ValueError):
            merge_bracket(frames, [0.01, 0.02])

    def test_rejects_a_time_count_that_does_not_match(self):
        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
        with pytest.raises(ValueError):
            merge_bracket(frames, [0.01, 0.02])

    @pytest.mark.parametrize("bad", [[0.0, 0.01], [-1.0, 0.01], [float("nan"), 0.01]])
    def test_rejects_non_positive_or_non_finite_times(self, bad):
        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]
        with pytest.raises(ValueError):
            merge_bracket(frames, bad)

    def test_rejects_a_non_rgb_frame(self):
        frames = [np.zeros((8, 8), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8)]
        with pytest.raises(ValueError):
            merge_bracket(frames, [0.01, 0.02])
