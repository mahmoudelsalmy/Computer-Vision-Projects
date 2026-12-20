import cv2
import numpy as np
import pytest

from src.dataset import class_mapping
from src.model import ArabicCharCNN
from src.pipeline import classify_image_array, classify_image_path


@pytest.fixture(scope="module")
def model():
    import torch

    torch.manual_seed(0)
    net = ArabicCharCNN()
    net.eval()
    return net


@pytest.fixture(scope="module")
def classes():
    return class_mapping()


def test_blank_image_yields_no_units(model, classes):
    blank = np.zeros((80, 120), dtype=np.uint8)
    result = classify_image_array(blank, model, classes)
    assert result["components"] == 0
    assert result["units"] == 0
    assert result["predictions"] == []
    assert result["text"] == ""


def test_single_glyph_is_classified(model, classes):
    canvas = np.zeros((64, 64), dtype=np.uint8)
    cv2.ellipse(canvas, (32, 32), (8, 10), 0, 0, 360, 255, -1)
    result = classify_image_array(canvas, model, classes)
    assert result["units"] == 1
    prediction = result["predictions"][0]
    assert 0 <= prediction["index"] < len(classes)
    assert prediction["char"] == classes[prediction["index"]]["char"]
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert len(result["text"]) == 1


def test_unreadable_path_raises(model, classes, tmp_path):
    missing = tmp_path / "nope.png"
    with pytest.raises(FileNotFoundError):
        classify_image_path(missing, model, classes)

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(FileNotFoundError):
        classify_image_path(corrupt, model, classes)


def test_dark_ink_on_light_page_is_segmented(model, classes, tmp_path):
    page = np.full((80, 120), 250, dtype=np.uint8)
    cv2.rectangle(page, (30, 25), (50, 55), 10, -1)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), page)
    result = classify_image_path(path, model, classes)
    assert result["units"] == 1
    assert result["predictions"][0]["w"] >= 18


def test_reading_order_is_right_to_left(model, classes):
    canvas = np.zeros((60, 160), dtype=np.uint8)
    cv2.rectangle(canvas, (10, 20), (30, 40), 255, -1)
    cv2.rectangle(canvas, (110, 20), (130, 40), 255, -1)
    result = classify_image_array(canvas, model, classes, group=False)
    assert result["units"] == 2
    xs = [item["x"] for item in result["predictions"]]
    assert xs == sorted(xs, reverse=True)
