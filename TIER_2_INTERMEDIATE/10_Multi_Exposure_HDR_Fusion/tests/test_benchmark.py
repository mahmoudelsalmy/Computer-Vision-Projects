"""The benchmark's own definitions, checked on small hand-made cases."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "scripts" / "benchmark.py"


def load_benchmark_module():
    spec = importlib.util.spec_from_file_location("hdr_benchmark", BENCHMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark_module()


class TestValidDynamicRange:
    def test_a_perfect_estimate_covers_the_whole_range(self, benchmark):
        rng = np.random.default_rng(0)
        reference = np.exp(rng.uniform(np.log(0.1), np.log(1000.0), size=(64, 64)))
        value, recovered = benchmark.valid_dynamic_range(reference, reference)
        assert value == pytest.approx(np.log2(1000.0 / 0.1), abs=0.3)
        assert recovered == pytest.approx(1.0)

    def test_an_estimate_that_clips_the_highlights_loses_range(self, benchmark):
        rng = np.random.default_rng(1)
        reference = np.exp(rng.uniform(np.log(0.1), np.log(1000.0), size=(64, 64)))
        estimate = np.minimum(reference, 10.0)
        value, recovered = benchmark.valid_dynamic_range(estimate, reference)
        assert value < np.log2(1000.0 / 0.1) - 3.0
        assert recovered < 0.8

    def test_a_constant_scale_is_absorbed(self, benchmark):
        rng = np.random.default_rng(2)
        reference = np.exp(rng.uniform(np.log(0.1), np.log(1000.0), size=(64, 64)))
        value, _ = benchmark.valid_dynamic_range(reference * 12.5, reference)
        assert value == pytest.approx(benchmark.valid_dynamic_range(reference, reference)[0], abs=1e-6)

    def test_too_few_pixels_gives_nan(self, benchmark):
        value, recovered = benchmark.valid_dynamic_range(
            np.ones((4, 4)), np.ones((4, 4))
        )
        assert np.isnan(value)
        assert recovered == 0.0


class TestAggregation:
    def make_record(self, scene, rmse, clipped):
        return {
            "scene": scene,
            "runs": {
                "fixed_exif_times": {
                    "pipeline": "fixed_exif_times",
                    "clipped_high": clipped,
                    "clipped_low": 0.0,
                    "dr_valid_stops": 10.0,
                    "dr_gain_stops": 0.5,
                    "recovered_fraction": 0.95,
                    "log_rmse_stops": rmse,
                    "radiance_scale": 1.0,
                    "psnr_db": 34.0,
                }
            },
            "errors": {},
            "scene_range_stops": 11.0,
            "exposure_span_stops": 6.0,
            "brightest_input_clipped_high": 0.6,
            "darkest_input_clipped_low": 0.1,
            "single_frame_dr_stops": 9.5,
            "merge_fallback_fraction": 0.002,
        }

    def test_mean_and_std_are_computed_per_pipeline(self, benchmark):
        records = [self.make_record(0, 0.1, 0.01), self.make_record(1, 0.3, 0.03)]
        summary = benchmark.aggregate(records)
        entry = summary["pipelines"]["fixed_exif_times"]["log_rmse_stops"]
        assert entry["mean"] == pytest.approx(0.2)
        assert entry["std"] == pytest.approx(0.1)
        assert entry["n"] == 2

    def test_tables_render_without_a_run(self, benchmark):
        summary = benchmark.aggregate([self.make_record(0, 0.1, 0.01)])
        table = benchmark.format_pipeline_table(summary)
        assert "Pipeline, EXIF times" in table
        assert "not run" in table
        inputs = benchmark.format_input_table(summary)
        assert "Scene dynamic range" in inputs
