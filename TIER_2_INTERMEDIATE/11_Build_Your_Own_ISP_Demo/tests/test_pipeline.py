"""Tests for the composed pipeline."""

import numpy as np
import pytest

import cfa
import pipeline
import synth


def _raw(pattern="RGGB", height=24, width=32, seed=0):
    rng = np.random.default_rng(seed)
    scene = rng.integers(0, 256, size=(height, width, 3)).astype(np.uint8)
    return cfa.mosaic(scene, pattern).astype(np.float32)


def test_pipeline_output_range_and_dtype():
    run = pipeline.run_pipeline(_raw())
    final = run.final_uint8()
    assert final.shape == (24, 32, 3)
    assert final.dtype == np.uint8
    assert final.min() >= 0 and final.max() <= 255


def test_pipeline_records_the_documented_stage_order():
    run = pipeline.run_pipeline(_raw())
    assert run.names == [
        "raw",
        "black_level",
        "demosaic",
        "white_balance",
        "colour_correction",
        "gamma",
    ]
    assert run.stage("demosaic").shape == (24, 32, 3)
    assert run.stage("raw").shape == (24, 32)


def test_sharpening_is_appended_only_when_requested():
    without = pipeline.run_pipeline(_raw())
    with_sharpen = pipeline.run_pipeline(_raw(), pipeline.ISPConfig(sharpen_amount=0.5))
    assert "sharpen" not in without.names
    assert with_sharpen.names[-1] == "sharpen"
    assert not np.array_equal(with_sharpen.final(), without.final())


def test_pipeline_is_deterministic():
    first = pipeline.run_pipeline(_raw(seed=4))
    second = pipeline.run_pipeline(_raw(seed=4))
    assert np.array_equal(first.final_uint8(), second.final_uint8())


def test_wrong_bayer_pattern_is_rejected():
    with pytest.raises(ValueError) as error:
        pipeline.ISPConfig(pattern="RGBG")
    assert "RGGB" in str(error.value)


def test_unknown_demosaic_method_is_rejected_by_the_config():
    with pytest.raises(ValueError):
        pipeline.ISPConfig(demosaic="lanczos")


def test_unknown_white_balance_method_is_rejected_by_the_config():
    with pytest.raises(ValueError):
        pipeline.ISPConfig(white_balance="retinex")


def test_non_positive_gamma_is_rejected():
    with pytest.raises(ValueError):
        pipeline.ISPConfig(gamma=0.0)


def test_odd_sized_mosaic_is_rejected():
    raw = np.zeros((7, 8), dtype=np.float32)
    with pytest.raises(ValueError) as error:
        pipeline.run_pipeline(raw)
    assert "even" in str(error.value)


def test_colour_input_is_rejected_as_a_mosaic():
    with pytest.raises(ValueError):
        pipeline.run_pipeline(np.zeros((8, 8, 3), dtype=np.float32))


def test_missing_stage_lookup_raises_a_clear_error():
    run = pipeline.run_pipeline(_raw())
    with pytest.raises(KeyError) as error:
        run.stage("denoise")
    assert "denoise" in str(error.value)


def test_black_level_is_applied_before_demosaic():
    scene = synth.make_ground_truth(height=64, width=64)
    raw = cfa.mosaic(scene, "RGGB").astype(np.float32)
    config = pipeline.ISPConfig(black_level=16.0, white_level=235.0)
    run = pipeline.run_pipeline(raw, config)
    assert np.allclose(run.stage("black_level"), np.clip((raw - 16.0) / 219.0, 0, 1), atol=1e-6)


def test_as_uint8_returns_every_stage():
    run = pipeline.run_pipeline(_raw())
    converted = run.as_uint8()
    assert set(converted) == set(run.names)
    for image in converted.values():
        assert image.dtype == np.uint8


@pytest.mark.parametrize("pattern", cfa.PATTERNS)
def test_every_pattern_runs_end_to_end(pattern):
    run = pipeline.run_pipeline(_raw(pattern=pattern), pipeline.ISPConfig(pattern=pattern))
    assert run.final_uint8().shape == (24, 32, 3)
