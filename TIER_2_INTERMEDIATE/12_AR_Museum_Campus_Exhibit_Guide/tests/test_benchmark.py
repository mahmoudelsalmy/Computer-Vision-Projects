"""Smoke tests for the benchmark harness itself."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import benchmark  # noqa: E402

from ar_exhibit.markers import MarkerDetector  # noqa: E402
from ar_exhibit.synthetic import SyntheticCamera  # noqa: E402


def test_case_list_is_complete_and_deterministic():
    cases = benchmark.build_cases(distances=(0.5, 1.0), angles=(0.0, 45.0), marker_ids=(0, 1))

    def signature(items):
        return [(item.marker_id, item.distance_m, item.yaw_deg, item.roll_deg, item.index) for item in items]

    assert len(cases) == 8
    assert signature(benchmark.build_cases(distances=(0.5, 1.0), angles=(0.0, 45.0), marker_ids=(0, 1))) == signature(cases)


def test_default_case_count_meets_the_evaluation_floor():
    assert len(benchmark.build_cases()) >= 100


def test_run_case_reports_a_detected_close_marker():
    camera = SyntheticCamera.default(1280, 720, 900.0)
    case = benchmark.build_cases(distances=(0.6,), angles=(0.0,), marker_ids=(0,))[0]

    row = benchmark.run_case(case, camera, MarkerDetector(), camera.intrinsics())

    assert row["detected"] is True
    assert row["pose_estimated"] is True
    assert row["rotation_error_deg"] < 2.0
    assert row["reprojection_error_px"] < 1.0
    assert row["true_side_px"] > 100


def test_aggregate_groups_cases_into_cells():
    camera = SyntheticCamera.default(1280, 720, 900.0)
    cases = benchmark.build_cases(distances=(0.6,), angles=(0.0, 30.0), marker_ids=(0, 1))
    rows = [benchmark.run_case(case, camera, MarkerDetector(), camera.intrinsics()) for case in cases]

    cells = benchmark.aggregate(rows)

    assert len(cells) == 2
    assert all(cell["cases"] == 2 for cell in cells)
    assert all(0.0 <= cell["detection_rate"] <= 1.0 for cell in cells)
    assert all(np.isfinite(cell["median_rotation_error_deg"]) for cell in cells)


def test_markdown_tables_include_the_summary_rows():
    camera = SyntheticCamera.default(1280, 720, 900.0)
    cases = benchmark.build_cases(distances=(0.6,), angles=(0.0,), marker_ids=(0,))
    rows = [benchmark.run_case(case, camera, MarkerDetector(), camera.intrinsics()) for case in cases]

    tables = benchmark.markdown_tables(benchmark.aggregate(rows))

    assert "Pooled over all viewing angles" in tables
    assert "Detection rate by distance and viewing angle" in tables
    assert "0.6 m" in tables
