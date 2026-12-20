"""End-to-end tests through the pipeline and the command-line interface."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from bubblesheet import cli, pipeline, synth, template


def write_sheet(tmp_path, marks, name="sheet.png", captured=False, seed=11):
    rng = np.random.default_rng(seed)
    sheet = synth.fill_sheet(marks, rng=rng)
    if captured:
        sheet = synth.simulate_capture(sheet, rng)
    path = tmp_path / name
    assert cv2.imwrite(str(path), sheet)
    return path


def test_pipeline_grades_a_filled_sheet(tmp_path):
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    key = ["A"] * template.N_QUESTIONS
    path = write_sheet(tmp_path, marks)
    result = pipeline.grade_image(path, key=key)
    assert result.report.correct == template.N_QUESTIONS
    assert result.report.percent == pytest.approx(100.0)
    assert result.detection.method == "markers"
    assert result.grid.source == "detected"


def test_pipeline_grades_a_photographed_sheet(tmp_path):
    marks = [[index % template.N_CHOICES] for index in range(template.N_QUESTIONS)]
    key = [template.CHOICE_LETTERS[index % template.N_CHOICES] for index in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks, captured=True)
    result = pipeline.grade_image(path, key=key)
    assert result.report.correct == template.N_QUESTIONS


def test_pipeline_without_key_reports_no_score(tmp_path):
    marks = [[2] for _ in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks)
    result = pipeline.grade_image(path)
    assert result.report is None
    assert result.answers[0] == "C"


def test_overlay_has_the_same_size_as_the_rectified_sheet(tmp_path):
    marks = [[1] for _ in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks)
    result = pipeline.grade_image(path, key=["B"] * template.N_QUESTIONS)
    assert result.annotated.shape == result.rectified.shape


def test_manual_grid_override_still_scores(tmp_path):
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks)
    geometry = template.layout()
    first = geometry["cells"][0]["center"]
    override = ((first[0], first[1]), (geometry["choice_pitch"], geometry["row_pitch"]))
    result = pipeline.grade_image(path, grid_override=override)
    assert result.grid.source == "manual"
    assert result.answers[0] == "A"


def test_cli_grade_writes_json_and_images(tmp_path):
    marks = [[4] for _ in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks)
    out_json = tmp_path / "result.json"
    save_dir = tmp_path / "out"
    code = cli.main(
        [
            "grade",
            str(path),
            "--key",
            "E" * template.N_QUESTIONS,
            "--json",
            str(out_json),
            "--save-dir",
            str(save_dir),
        ]
    )
    assert code == 0
    payload = json.loads(out_json.read_text())
    assert payload["score"]["correct"] == template.N_QUESTIONS
    assert payload["detection"]["method"] == "markers"
    assert (save_dir / "sheet_rectified.png").exists()
    assert (save_dir / "sheet_scored.png").exists()


def test_cli_reports_missing_file_with_exit_code(tmp_path, capsys):
    code = cli.main(["grade", str(tmp_path / "missing.png")])
    assert code == 2
    assert "error" in capsys.readouterr().err


def test_cli_rejects_key_of_the_wrong_length(tmp_path, capsys):
    marks = [[0] for _ in range(template.N_QUESTIONS)]
    path = write_sheet(tmp_path, marks)
    code = cli.main(["grade", str(path), "--key", "AAAA"])
    assert code == 2
    assert "answers" in capsys.readouterr().err


def test_cli_render_template_writes_files(tmp_path):
    code = cli.main(
        ["render-template", "--out-dir", str(tmp_path), "--width", "620", "--height", "877", "--no-pdf"]
    )
    assert code == 0
    assert (tmp_path / "answer_sheet_template.png").exists()


def test_committed_template_matches_the_renderer():
    """The committed asset must be the renderer's output, not a hand-drawn file."""
    from pathlib import Path

    asset = Path(__file__).resolve().parents[1] / "assets" / "answer_sheet_template.png"
    if not asset.exists():
        pytest.skip("template asset not present")
    stored = cv2.imread(str(asset))
    assert stored.shape == (template.PRINT_HEIGHT, template.PRINT_WIDTH, 3)
    difference = cv2.absdiff(stored, template.render(template.PRINT_WIDTH, template.PRINT_HEIGHT))
    assert float(np.mean(difference)) < 0.5
