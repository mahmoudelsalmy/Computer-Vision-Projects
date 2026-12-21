"""Tests for the command-line interface and the step-through demo."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import cfa
import cli
import synth


@pytest.fixture()
def mosaic_file(tmp_path: Path) -> Path:
    scene = synth.make_ground_truth(height=64, width=64, seed=3)
    mosaic = cfa.mosaic(scene, "RGGB")
    path = tmp_path / "raw.png"
    assert cv2.imwrite(str(path), mosaic)
    return path


def test_run_writes_an_output_image(mosaic_file, tmp_path):
    output = tmp_path / "out.png"
    assert cli.main(["run", "--input", str(mosaic_file), "-o", str(output)]) == 0
    assert output.exists()
    written = cv2.imread(str(output))
    assert written is not None
    assert written.shape == (64, 64, 3)


def test_run_on_the_synthetic_scene(tmp_path):
    output = tmp_path / "synthetic.png"
    assert cli.main(["run", "--synthetic", "-o", str(output), "--width", "64", "--height", "64"]) == 0
    assert output.exists()


def test_missing_input_returns_an_input_error(tmp_path, capsys):
    code = cli.main(["run", "--input", str(tmp_path / "absent.png")])
    assert code == cli.EXIT_INPUT_ERROR
    assert "not found" in capsys.readouterr().err


def test_undecodable_input_returns_an_input_error(tmp_path, capsys):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"this is not an image")
    code = cli.main(["run", "--input", str(broken)])
    assert code == cli.EXIT_INPUT_ERROR
    assert "could not decode" in capsys.readouterr().err


def test_odd_sized_mosaic_returns_an_input_error(tmp_path, capsys):
    path = tmp_path / "odd.png"
    assert cv2.imwrite(str(path), np.zeros((7, 9), dtype=np.uint8))
    code = cli.main(["run", "--input", str(path)])
    assert code == cli.EXIT_INPUT_ERROR
    assert "even" in capsys.readouterr().err


def test_colour_input_is_mosaicked_with_a_note(tmp_path, capsys):
    scene = synth.make_ground_truth(height=64, width=64, seed=1)
    path = tmp_path / "photo.png"
    assert cv2.imwrite(str(path), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    output = tmp_path / "out.png"
    assert cli.main(["run", "--input", str(path), "-o", str(output), "--pattern", "BGGR"]) == 0
    assert "colour image" in capsys.readouterr().err
    assert output.exists()


def test_step_through_writes_every_stage(mosaic_file, tmp_path, capsys):
    stages_dir = tmp_path / "stages"
    assert cli.main(["step", "--input", str(mosaic_file), "--out-dir", str(stages_dir), "--no-wait"]) == 0
    written = sorted(stages_dir.glob("*.png"))
    assert len(written) == 6
    assert written[0].name.startswith("01_raw")
    assert written[-1].name.endswith("_gamma.png")
    output = capsys.readouterr().out
    assert "ISP step-through" in output
    assert "demosaic" in output


def test_evaluate_writes_metrics(tmp_path):
    output = tmp_path / "results"
    code = cli.main(
        ["evaluate", "--out", str(output), "--seed", "7", "--width", "64", "--height", "64", "--skip-figures"]
    )
    assert code == 0
    payload = json.loads((output / "metrics.json").read_text())
    assert payload["seed"] == 7
    assert payload["scene"]["synthetic"] is True
    assert len(payload["demosaic"]["rows"]) == 16
    assert len(payload["white_balance"]["rows"]) == 5
    assert len(payload["gamma"]) == 4
    assert (output / "metrics.md").exists()
    for row in payload["demosaic"]["rows"]:
        assert np.isfinite(row["psnr_db"])


def test_sheet_writes_a_figure(tmp_path):
    output = tmp_path / "sheet.png"
    assert cli.main(["sheet", "--synthetic", "-o", str(output), "--width", "64", "--height", "64"]) == 0
    assert output.exists()
    assert output.stat().st_size > 1000


def test_synthetic_writes_scene_mosaic_and_output(tmp_path):
    output = tmp_path / "demo"
    assert cli.main(["synthetic", "--out-dir", str(output), "--width", "64", "--height", "64"]) == 0
    names = {path.name for path in output.iterdir()}
    assert names == {
        "synthetic_ground_truth.png",
        "synthetic_bayer_mosaic.png",
        "synthetic_pipeline_output.png",
    }


def test_run_without_input_or_synthetic_flag_fails(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "-o", str(tmp_path / "out.png")])


def test_real_command_requires_a_raw_path():
    with pytest.raises(SystemExit):
        cli.main(["real"])


def test_real_command_reports_a_missing_file(tmp_path, capsys):
    missing = tmp_path / "absent.cr3"
    code = cli.main(["real", "--raw", str(missing)])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_wb_fixed_without_gains_is_an_input_error(tmp_path):
    code = cli.main(["run", "--synthetic", "--wb", "fixed", "-o", str(tmp_path / "out.png")])
    assert code == 2


def test_wb_fixed_with_gains_runs(tmp_path):
    output = tmp_path / "fixed.png"
    code = cli.main(
        [
            "run",
            "--synthetic",
            "--wb",
            "fixed",
            "--wb-gains",
            "1.8,1.0,1.5",
            "--width",
            "64",
            "--height",
            "64",
            "-o",
            str(output),
        ]
    )
    assert code == 0
    assert output.exists()


def test_wb_gains_must_have_three_values(tmp_path):
    code = cli.main(
        ["run", "--synthetic", "--wb", "fixed", "--wb-gains", "1.8,1.0", "-o", str(tmp_path / "x.png")]
    )
    assert code == 2
