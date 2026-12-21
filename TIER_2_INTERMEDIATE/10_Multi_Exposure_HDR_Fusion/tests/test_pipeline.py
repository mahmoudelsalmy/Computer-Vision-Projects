"""End-to-end pipeline and command-line behaviour."""

import json

import numpy as np
import pytest
from PIL import Image

from hdr_fusion.cli import main as cli_main
from hdr_fusion.exposure import MissingExposureMetadataError
from hdr_fusion.io import luminance
from hdr_fusion.metrics import clipping_fractions, log_error_stats
from hdr_fusion.pipeline import format_report, run_pipeline
from hdr_fusion.synthetic import (
    bracket_times,
    render_bracket,
    scene_range_stops,
    synthetic_scene,
    write_jpeg_with_exif,
)

SIZE = (96, 72)  # width, height


def write_bracket(tmp_path, seed=11, with_exif=True):
    """Render a small bracket to disk and return its paths, times and ground truth."""
    rng = np.random.default_rng(seed)
    radiance = synthetic_scene(rng, SIZE[1], SIZE[0])
    times = bracket_times(rng, radiance)
    frames = render_bracket(radiance, times, rng)
    paths = []
    for index, (frame, exposure) in enumerate(zip(frames, times)):
        path = tmp_path / f"frame{index}.jpg"
        if with_exif:
            write_jpeg_with_exif(path, frame, float(exposure))
        else:
            Image.fromarray(frame, mode="RGB").save(str(path), quality=92)
        paths.append(str(path))
    return paths, times, frames, radiance


class TestPipeline:
    def test_fuses_a_bracket_and_beats_the_brightest_frame_on_clipping(self, tmp_path):
        paths, times, frames, radiance = write_bracket(tmp_path)
        result = run_pipeline(paths)

        assert result.ldr.shape == (SIZE[1], SIZE[0], 3)
        assert result.ldr.dtype == np.uint8
        # EXIF stores the time as a rational, so allow the rounding it implies.
        assert result.bracket.times == pytest.approx(times, rel=1e-3)
        assert set(result.bracket.sources) == {"exif"}

        brightest = int(np.argmax(times))
        before = clipping_fractions(frames[brightest])["clipped_high"]
        after = result.stats["clipping"]["fused"]["clipped_high"]
        assert before > 0.1
        assert after < before / 2.0

    def test_recovered_radiance_tracks_ground_truth(self, tmp_path):
        paths, times, frames, radiance = write_bracket(tmp_path, seed=4)
        result = run_pipeline(paths)
        error = log_error_stats(luminance(result.radiance), luminance(radiance))
        assert error["log_rmse"] < 0.4
        assert error["scale"] == pytest.approx(1.0, abs=0.35)

    def test_output_is_brighter_than_a_single_mid_frame_in_the_shadows(self, tmp_path):
        paths, times, frames, radiance = write_bracket(tmp_path, seed=8)
        result = run_pipeline(paths)
        # The darkest frame crushes the shadow; the fused output must not.
        darkest = frames[int(np.argmin(times))]
        assert clipping_fractions(darkest)["clipped_low"] > 0.01
        assert result.stats["clipping"]["fused"]["clipped_low"] < 0.05

    def test_explicit_times_work_without_exif(self, tmp_path):
        paths, times, frames, radiance = write_bracket(tmp_path, with_exif=False)
        result = run_pipeline(paths, exposures=[f"{t:.8f}" for t in times])
        assert result.ldr.shape == (SIZE[1], SIZE[0], 3)
        assert set(result.bracket.sources) == {"explicit"}

    def test_missing_exif_stops_the_run(self, tmp_path):
        paths, _, _, _ = write_bracket(tmp_path, with_exif=False)
        with pytest.raises(MissingExposureMetadataError):
            run_pipeline(paths)

    def test_all_tone_mappers_produce_output(self, tmp_path):
        paths, _, _, _ = write_bracket(tmp_path)
        for method in ("reinhard", "log", "linear"):
            result = run_pipeline(paths, method=method)
            assert result.ldr.max() > 0
            assert result.tonemap_params["tonemap"] == method

    def test_report_contains_the_exposures_and_clipping(self, tmp_path):
        paths, times, _, _ = write_bracket(tmp_path)
        text = format_report(run_pipeline(paths))
        assert "Bracket span" in text
        assert "exif" in text
        assert "fused output" in text
        assert "Tone mapping" in text

    def test_scene_range_is_reported_for_the_synthetic_scene(self, tmp_path):
        _, _, _, radiance = write_bracket(tmp_path)
        assert scene_range_stops(radiance) > 5.0


class TestCli:
    def test_writes_the_output_image(self, tmp_path):
        paths, _, _, _ = write_bracket(tmp_path)
        output = tmp_path / "out" / "fused.jpg"
        code = cli_main(paths + ["-o", str(output), "--quiet"])
        assert code == 0
        assert output.exists()
        assert Image.open(output).size == SIZE

    def test_prints_a_report_by_default(self, tmp_path, capsys):
        paths, _, _, _ = write_bracket(tmp_path)
        output = tmp_path / "fused.jpg"
        assert cli_main(paths + ["-o", str(output)]) == 0
        captured = capsys.readouterr()
        assert "fused output" in captured.out
        assert "Wrote" in captured.out

    def test_json_report_is_parseable(self, tmp_path, capsys):
        paths, _, _, _ = write_bracket(tmp_path)
        output = tmp_path / "fused.jpg"
        assert cli_main(paths + ["-o", str(output), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["tonemap"]["tonemap"] == "reinhard"
        assert len(payload["exposure"]["exposure_seconds"]) == len(paths)
        assert payload["clipping"]["fused"]["clipped_high"] >= 0.0
        assert payload["output"] == str(output)

    def test_missing_exif_returns_two_and_explains(self, tmp_path, capsys):
        paths, _, _, _ = write_bracket(tmp_path, with_exif=False)
        code = cli_main(paths + ["-o", str(tmp_path / "out.jpg")])
        captured = capsys.readouterr()
        assert code == 2
        assert "error:" in captured.err
        assert "ExposureTime" in captured.err
        assert not (tmp_path / "out.jpg").exists()

    def test_unreadable_input_returns_two(self, tmp_path, capsys):
        broken = tmp_path / "broken.jpg"
        broken.write_text("not an image")
        code = cli_main([str(broken), str(broken), "-o", str(tmp_path / "out.jpg")])
        assert code == 2
        assert "error:" in capsys.readouterr().err

    def test_mismatched_sizes_return_two(self, tmp_path, capsys):
        first = tmp_path / "a.png"
        second = tmp_path / "b.png"
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(str(first))
        Image.fromarray(np.zeros((16, 32, 3), dtype=np.uint8), mode="RGB").save(str(second))
        code = cli_main([str(first), str(second), "-o", str(tmp_path / "out.jpg")])
        assert code == 2
        assert "same pixel size" in capsys.readouterr().err

    def test_exposures_flag_accepts_fractions(self, tmp_path):
        paths, times, _, _ = write_bracket(tmp_path, with_exif=False)
        output = tmp_path / "fused.jpg"
        flag = ",".join(f"{t:.8f}" for t in times)
        assert cli_main(paths + ["-o", str(output), "--exposures", flag, "--quiet"]) == 0
        assert output.exists()

    def test_radiance_output_is_written(self, tmp_path):
        paths, _, _, _ = write_bracket(tmp_path)
        output = tmp_path / "fused.jpg"
        radiance_path = tmp_path / "radiance.hdr"
        assert cli_main(paths + ["-o", str(output), "--radiance-out", str(radiance_path), "--quiet"]) == 0
        assert radiance_path.exists()
        assert radiance_path.stat().st_size > 0

    def test_unknown_tonemapper_is_rejected_by_the_parser(self, tmp_path):
        paths, _, _, _ = write_bracket(tmp_path)
        with pytest.raises(SystemExit) as error:
            cli_main(paths + ["--tonemap", "nope"])
        assert error.value.code == 2

    def test_missing_argument_exits(self):
        with pytest.raises(SystemExit):
            cli_main([])
