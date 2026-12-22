import numpy as np
import pytest

from dataset import choose_crop_origin
from density import (
    adaptive_sigma,
    crop_points,
    downsample_density,
    integrate_count,
    points_to_density_map,
    upsample_density,
)


def test_density_aware_crop_sampler_prefers_dense_candidate_regions():
    points = np.asarray([[x, y] for x in range(5, 45, 5) for y in range(5, 45, 5)],
                        dtype=np.float64)
    uniform = choose_crop_origin(100, 100, 30, points, np.random.default_rng(7))
    dense = choose_crop_origin(100, 100, 30, points, np.random.default_rng(7),
                               density_aware=True, candidates=24)
    def count(origin):
        x0, y0 = origin
        return int(((points[:, 0] >= x0) & (points[:, 0] < x0 + 30)
                    & (points[:, 1] >= y0) & (points[:, 1] < y0 + 30)).sum())
    assert count(dense) >= count(uniform)


def test_density_aware_crop_sampler_is_reproducible():
    points = np.asarray([[10, 10], [12, 12], [50, 50], [52, 52]], dtype=np.float64)
    first = choose_crop_origin(80, 80, 24, points, np.random.default_rng(3), True)
    second = choose_crop_origin(80, 80, 24, points, np.random.default_rng(3), True)
    assert first == second


def test_known_points_integrate_to_the_point_count():
    points = [(64, 64), (100, 80), (150, 120)]
    density = points_to_density_map(points, 200, 200, sigma=3.0)
    assert density.shape == (200, 200)
    assert density.min() >= 0
    assert integrate_count(density) == pytest.approx(3.0, abs=1e-4)


def test_density_peaks_at_the_annotated_positions():
    points = [(30, 40), (120, 90)]
    density = points_to_density_map(points, 160, 160, sigma=2.0)
    for x, y in points:
        window = density[y - 3:y + 4, x - 3:x + 4]
        assert window.max() == pytest.approx(density.max(), rel=1e-6)


def test_empty_annotation_produces_an_all_zero_map():
    density = points_to_density_map(np.zeros((0, 2)), 50, 60)
    assert density.shape == (50, 60)
    assert integrate_count(density) == 0.0


def test_points_outside_the_map_are_ignored():
    points = [(32, 32), (-20, 10), (500, 500)]
    density = points_to_density_map(points, 64, 64, sigma=2.0)
    assert integrate_count(density) == pytest.approx(1.0, abs=1e-4)


def test_uniform_map_integrates_to_area_times_value():
    density = np.full((10, 10), 0.5, dtype=np.float32)
    assert integrate_count(density) == pytest.approx(50.0)


def test_per_point_sigma_is_accepted():
    points = [(20, 20), (60, 60)]
    density = points_to_density_map(points, 80, 80, sigma=[2.0, 4.0])
    assert integrate_count(density) == pytest.approx(2.0, abs=1e-4)


def test_sigma_length_must_match_points():
    with pytest.raises(ValueError):
        points_to_density_map([(10, 10), (20, 20)], 40, 40, sigma=[2.0])


def test_adaptive_sigma_is_smaller_in_a_dense_cluster():
    dense = np.array([[50 + i, 50] for i in range(6)], dtype=np.float64)
    sparse = np.array([[10, 10], [300, 300]], dtype=np.float64)
    sigma = adaptive_sigma(np.vstack([dense, sparse]), k=3, beta=0.3)
    assert sigma[:6].mean() < sigma[6:].mean()
    assert np.all(sigma > 0)


def test_adaptive_sigma_falls_back_for_tiny_point_sets():
    sigma = adaptive_sigma([(5.0, 5.0)], default=4.0)
    assert sigma == pytest.approx([4.0])


def test_downsample_preserves_the_integral():
    rng = np.random.default_rng(0)
    density = rng.random((28, 36)).astype(np.float32)
    reduced = downsample_density(density, 4)
    assert reduced.shape == (7, 9)
    assert integrate_count(reduced) == pytest.approx(integrate_count(density), rel=1e-5)


def test_downsample_handles_non_multiple_sizes():
    density = np.ones((30, 33), dtype=np.float32)
    reduced = downsample_density(density, 4)
    assert reduced.shape == (8, 9)
    assert integrate_count(reduced) == pytest.approx(30 * 33)


def test_upsample_preserves_the_integral():
    density = np.ones((8, 8), dtype=np.float32) * 0.5
    enlarged = upsample_density(density, 32, 32)
    assert enlarged.shape == (32, 32)
    assert integrate_count(enlarged) == pytest.approx(integrate_count(density), rel=0.02)


def test_crop_points_translates_and_filters():
    points = np.array([[10, 10], [60, 60], [200, 200]], dtype=np.float64)
    local = crop_points(points, x0=5, y0=5, width=64, height=64)
    assert local.shape == (2, 2)
    assert np.allclose(local, [[5, 5], [55, 55]])


def test_invalid_map_size_is_rejected():
    with pytest.raises(ValueError):
        points_to_density_map([(1, 1)], 0, 10)
