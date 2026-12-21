import numpy as np
import pytest

from main import main, read_image_bgr


def test_missing_image_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_image_bgr(tmp_path / "does_not_exist.jpg")


def test_undecodable_image_raises_value_error(tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"this is not a jpeg")
    with pytest.raises(ValueError):
        read_image_bgr(broken)


def test_cli_baseline_mode_writes_an_overlay(tmp_path):
    import cv2

    source = np.full((120, 160, 3), 200, dtype=np.uint8)
    source[40:80, 40:120] = 30
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), source)
    output_path = tmp_path / "out.jpg"

    exit_code = main([str(image_path), "-o", str(output_path)])
    assert exit_code == 0
    assert output_path.is_file()


def test_cli_model_mode_writes_an_overlay_and_prints_a_count(tmp_path, capsys):
    import cv2
    import torch

    from model import DensityNet, save_model

    torch.manual_seed(0)
    model = DensityNet(width=8)
    checkpoint = save_model(model, tmp_path / "model.pt", {"stride": 4})

    image = np.full((96, 96, 3), 180, dtype=np.uint8)
    image[30:60, 30:60] = 40
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), image)
    output_path = tmp_path / "out.jpg"

    exit_code = main([str(image_path), "--model", str(checkpoint), "-o", str(output_path)])
    assert exit_code == 0
    assert output_path.is_file()
    assert "estimated people in frame" in capsys.readouterr().out
