import numpy as np
import pytest
import torch

from model import (
    DensityNet,
    load_model,
    predict_count,
    predict_density_map,
    preprocess_image,
    save_model,
)


def test_forward_output_shape():
    torch.manual_seed(0)
    model = DensityNet(width=8)
    batch = torch.zeros(2, 3, 64, 64)
    density = model(batch)
    assert density.shape == (2, 1, 16, 16)


def test_predicted_density_is_non_negative():
    torch.manual_seed(0)
    model = DensityNet(width=8)
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert predict_density_map(model, image).min() >= 0.0


def test_forward_pads_images_that_are_not_a_multiple_of_the_stride():
    model = DensityNet(width=8)
    density = model(torch.zeros(1, 3, 70, 50))
    assert density.shape == (1, 1, 18, 13)


def test_save_and_load_round_trip_reproduces_predictions(tmp_path):
    torch.manual_seed(0)
    model = DensityNet(width=8)
    config = {"part": "unit-test", "stride": 4, "crop": 64}
    path = save_model(model, tmp_path / "model.pt", config)
    reloaded, loaded_config = load_model(path)

    assert loaded_config["part"] == "unit-test"
    assert loaded_config["width"] == 8

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        original = model(preprocess_image(image))[0, 0].numpy()
        restored = reloaded(preprocess_image(image))[0, 0].numpy()
    assert np.allclose(original, restored, atol=1e-6)


def test_predict_density_map_matches_the_stride_grid():
    model = DensityNet(width=8)
    image = np.zeros((70, 100, 3), dtype=np.uint8)
    density = predict_density_map(model, image, stride=4)
    # sides are padded up to a multiple of the stride, so 70 -> 72 -> 18 cells
    assert density.shape == (18, 25)


def test_predict_count_on_an_empty_scene_is_finite_and_non_negative():
    model = DensityNet(width=8)
    blank = np.zeros((96, 96, 3), dtype=np.uint8)
    count = predict_count(model, blank)
    assert np.isfinite(count)
    assert count >= 0.0


def test_large_images_are_processed_in_tiles():
    model = DensityNet(width=8)
    image = np.zeros((600, 640, 3), dtype=np.uint8)
    density = predict_density_map(model, image, stride=4, max_tile=512, overlap=64)
    assert density.shape == (150, 160)
    assert density.min() >= 0.0


def test_greyscale_input_is_accepted():
    model = DensityNet(width=8)
    image = np.full((40, 40), 128, dtype=np.uint8)
    assert predict_density_map(model, image).shape == (10, 10)


def test_missing_checkpoint_raises():
    with pytest.raises(FileNotFoundError):
        load_model("/nonexistent/checkpoint.pt")


def test_unsupported_stride_is_rejected():
    with pytest.raises(ValueError):
        DensityNet(width=8, stride=8)
