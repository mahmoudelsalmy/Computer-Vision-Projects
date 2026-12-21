"""End-to-end counting pipeline and command line behaviour."""

from __future__ import annotations

import json

import cv2
import pytest

from coin_counter.cli import main
from coin_counter.config import load_denominations
from coin_counter.counter import annotate, count_coins


def test_count_coins_totals_accepted_value(single_coin_image, config_path):
    # One 140 px circle at 0.175 mm/px is 24.5 mm, within 0.9 mm of a 1 pound coin.
    denominations = load_denominations(config_path)
    result = count_coins(single_coin_image, 0.175, denominations)
    assert result.detected == 1
    assert result.accepted == 1
    assert result.rejected == 0
    assert result.total_value == pytest.approx(1.0)
    assert result.coins[0].diameter_mm == pytest.approx(24.5, abs=0.6)


def test_count_coins_leaves_unmatched_circles_unassigned(single_coin_image, config_path):
    denominations = load_denominations(config_path)
    # 140 px at 0.35 mm/px is 49 mm: far from every denomination.
    result = count_coins(single_coin_image, 0.35, denominations)
    assert result.detected == 1
    assert result.accepted == 0
    assert result.rejected == 1
    assert result.total_value == 0.0


def test_count_coins_on_blank_image(blank_image, config_path):
    denominations = load_denominations(config_path)
    result = count_coins(blank_image, 0.2, denominations)
    assert result.detected == 0
    assert result.total_value == 0.0
    assert result.as_dict()["count"] == 0


def test_count_coins_rejects_bad_scale(single_coin_image, config_path):
    denominations = load_denominations(config_path)
    with pytest.raises(ValueError):
        count_coins(single_coin_image, 0.0, denominations)


def test_annotate_preserves_shape(single_coin_image, config_path):
    denominations = load_denominations(config_path)
    result = count_coins(single_coin_image, 0.175, denominations)
    annotated = annotate(single_coin_image, result)
    assert annotated.shape == single_coin_image.shape
    assert not (annotated == single_coin_image).all()


def test_result_serialises_to_json(single_coin_image, config_path):
    denominations = load_denominations(config_path)
    payload = count_coins(single_coin_image, 0.175, denominations).as_dict()
    assert json.loads(json.dumps(payload))["count"] == 1


def test_cli_writes_annotated_image(tmp_path, single_coin_image, config_path, capsys):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    output_path = tmp_path / "annotated.jpg"
    code = main(
        [
            str(image_path),
            "--mm-per-pixel",
            "0.175",
            "--config",
            str(config_path),
            "-o",
            str(output_path),
        ]
    )
    assert code == 0
    assert output_path.is_file()
    assert "total: 1.00 EGP" in capsys.readouterr().out


def test_cli_json_output(tmp_path, single_coin_image, config_path, capsys):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    code = main(
        [
            str(image_path),
            "--mm-per-pixel",
            "0.175",
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "out.jpg"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 1
    assert payload["total"] == pytest.approx(1.0)


def test_cli_calibrates_from_reference(tmp_path, single_coin_image, config_path, capsys):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    # A 100 px reference known to be 25 mm gives 0.25 mm/px, so the 140 px coin is 35 mm.
    code = main(
        [
            str(image_path),
            "--reference-px",
            "100",
            "--reference-mm",
            "25",
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "out.jpg"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mm_per_pixel"] == pytest.approx(0.25)
    assert payload["count"] == 0


def test_cli_missing_scale_returns_error(tmp_path, single_coin_image, config_path, capsys):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    code = main([str(image_path), "--config", str(config_path), "-o", str(tmp_path / "out.jpg")])
    assert code == 2
    assert "scale is required" in capsys.readouterr().err


def test_cli_conflicting_scales_return_error(tmp_path, single_coin_image, config_path):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    code = main(
        [
            str(image_path),
            "--mm-per-pixel",
            "0.2",
            "--reference-px",
            "100",
            "--reference-mm",
            "25",
            "--config",
            str(config_path),
            "-o",
            str(tmp_path / "out.jpg"),
        ]
    )
    assert code == 2


def test_cli_unreadable_input_returns_error(tmp_path, config_path, capsys):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    code = main([str(broken), "--mm-per-pixel", "0.2", "--config", str(config_path)])
    assert code == 2
    assert "could not be decoded" in capsys.readouterr().err


def test_cli_invalid_config_returns_error(tmp_path, single_coin_image):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    bad_config = tmp_path / "bad.json"
    bad_config.write_text('{"1pound": {"value": 1.0}}', encoding="utf-8")
    code = main(
        [str(image_path), "--mm-per-pixel", "0.2", "--config", str(bad_config), "-o", str(tmp_path / "o.jpg")]
    )
    assert code == 2


def test_cli_missing_config_returns_error(tmp_path, single_coin_image, capsys):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    code = main(
        [str(image_path), "--mm-per-pixel", "0.2", "--config", str(tmp_path / "absent.json")]
    )
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_cli_default_output_directory_is_created(tmp_path, single_coin_image, config_path):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), single_coin_image)
    output_path = tmp_path / "nested" / "dir" / "out.jpg"
    code = main(
        [str(image_path), "--mm-per-pixel", "0.175", "--config", str(config_path), "-o", str(output_path)]
    )
    assert code == 0
    assert output_path.is_file()
