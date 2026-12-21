"""Unit tests for the HPatches evaluation helpers (no dataset required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_hpatches import (  # noqa: E402
    ground_truth_transforms,
    grid_errors,
    scale_matrix,
    summarise,
)


def test_ground_truth_transforms_invert_recorded_homographies():
    truth = {2: np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}
    transforms = ground_truth_transforms(truth, [1.0, 1.0])
    assert np.allclose(transforms[0], np.eye(3))
    assert np.allclose(transforms[1], np.array([[1.0, 0.0, -10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))


def test_ground_truth_transforms_follow_view_scale():
    truth = {2: np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}
    transforms = ground_truth_transforms(truth, [0.5, 0.5])
    # Both views are halved, so the recorded 20 px shift becomes 10 px.
    assert np.allclose(transforms[1], np.array([[1.0, 0.0, -10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))


def test_scale_matrix_is_a_pure_scale():
    matrix = scale_matrix(0.25)
    point = matrix @ np.array([4.0, 8.0, 1.0])
    assert np.allclose(point, [1.0, 2.0, 1.0])


def test_grid_errors_are_zero_for_identical_transforms():
    matrix = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]])
    mean_px, max_px, within = grid_errors(matrix, matrix, (120, 90))
    assert mean_px == pytest.approx(0.0)
    assert max_px == pytest.approx(0.0)
    assert within == pytest.approx(1.0)


def test_grid_errors_measure_a_known_shift():
    truth = np.eye(3)
    shifted = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, 8.0], [0.0, 0.0, 1.0]])
    mean_px, max_px, within = grid_errors(shifted, truth, (120, 90))
    assert mean_px == pytest.approx(10.0)
    assert max_px == pytest.approx(10.0)
    assert within == pytest.approx(0.0)


def test_summarise_tolerates_a_failed_record():
    records = [
        {"sequence": "ok", "success": False, "pairwise": [], "error": "killed"},
        {
            "sequence": "good",
            "success": True,
            "correct": True,
            "reprojection_mean_px": 1.0,
            "reprojection_max_px": 2.0,
            "psnr_overlap_db": 30.0,
            "ssim_overlap": 0.9,
            "coverage_completeness": 0.99,
            "seconds": 1.5,
            "pairwise": [
                {
                    "view": 2,
                    "success": True,
                    "inlier_ratio": 0.9,
                    "reprojection_mean_px": 0.5,
                    "reprojection_max_px": 1.0,
                    "within_3px": 1.0,
                }
            ],
        },
    ]
    summary = summarise(records)
    assert summary["sequences"] == 2
    assert summary["stitched"] == 1
    assert summary["within_5px"] == 1
    assert summary["pairs"] == 1
    assert summary["failures"] == [{"sequence": "ok", "error": "killed"}]
