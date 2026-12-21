import numpy as np
import pytest

from metrics import DEFAULT_BANDS, band_metrics, count_metrics


def test_perfect_predictions_have_zero_error():
    values = [10.0, 200.0, 600.0]
    result = count_metrics(values, values)
    assert result["mae"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)
    assert result["pearson_r"] == pytest.approx(1.0)
    assert result["mean_bias"] == pytest.approx(0.0)


def test_known_errors_are_reproduced():
    predicted = [12.0, 190.0]
    truth = [10.0, 210.0]
    result = count_metrics(predicted, truth)
    assert result["mae"] == pytest.approx(11.0)
    assert result["rmse"] == pytest.approx(np.sqrt((4 + 400) / 2))
    assert result["mean_bias"] == pytest.approx(-9.0)
    assert result["n"] == 2


def test_correlation_is_nan_for_a_constant_prediction():
    result = count_metrics([5.0, 5.0, 5.0], [10.0, 20.0, 30.0])
    assert np.isnan(result["pearson_r"])


def test_bands_partition_the_ground_truth_counts():
    truth = [50.0, 120.0, 400.0, 800.0]
    predicted = [60.0, 100.0, 500.0, 700.0]
    bands = band_metrics(predicted, truth, DEFAULT_BANDS)
    assert [band["n"] for band in bands] == [1, 2, 1]
    assert bands[0]["mae"] == pytest.approx(10.0)
    assert bands[2]["mae"] == pytest.approx(100.0)


def test_empty_band_reports_nan_without_raising():
    bands = band_metrics([100.0], [100.0], DEFAULT_BANDS)
    assert bands[2]["n"] == 0
    assert np.isnan(bands[2]["mae"])


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        count_metrics([1.0, 2.0], [1.0])
