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


# --------------------------------------------------------------------------
# Pretrained-frontend model (src/model.py: MobileDensityNet)
# --------------------------------------------------------------------------

from model import (  # noqa: E402  (grouped with the class it tests)
    MOBILENET_STRIDE,
    MobileDensityNet,
    build_model,
)


def _tiny_pretrained_model() -> MobileDensityNet:
    """Random-init frontend: no download, same structure as the trained model."""
    torch.manual_seed(0)
    return MobileDensityNet(backbone="mobilenet_v3_large", pretrained=False)


def test_mobilenet_forward_output_shape_is_stride_eight():
    model = _tiny_pretrained_model()
    assert model.stride == MOBILENET_STRIDE == 8
    density = model(torch.zeros(2, 3, 64, 64))
    assert density.shape == (2, 1, 8, 8)


def test_mobilenet_pads_images_that_are_not_a_multiple_of_the_stride():
    model = _tiny_pretrained_model()
    density = model(torch.zeros(1, 3, 70, 50))
    assert density.shape == (1, 1, 9, 7)


def test_mobilenet_density_map_keeps_the_stride_grid():
    model = _tiny_pretrained_model()
    image = np.zeros((70, 100, 3), dtype=np.uint8)
    density = predict_density_map(model, image, stride=MOBILENET_STRIDE)
    assert density.shape == (9, 13)


def test_mobilenet_density_map_is_clipped_at_zero():
    model = _tiny_pretrained_model()
    with torch.no_grad():
        model.head.weight.normal_(0.0, 5.0)
        model.head.bias.fill_(0.0)
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        raw = model(preprocess_image(image, stride=MOBILENET_STRIDE))[0, 0].numpy()
    assert raw.min() < 0.0, "expected the linear head to emit negative values"
    assert predict_density_map(model, image, stride=MOBILENET_STRIDE).min() >= 0.0


def test_mobilenet_frontend_is_frozen_by_default():
    model = _tiny_pretrained_model()
    frontend = [p for name, p in model.named_parameters()
                if name.split(".")[0].startswith("stage")]
    head = [p for name, p in model.named_parameters()
            if not name.split(".")[0].startswith("stage")]
    assert frontend and head
    assert not any(p.requires_grad for p in frontend)
    assert all(p.requires_grad for p in head)


def test_mobilenet_train_backbone_unfreezes_the_frontend():
    model = MobileDensityNet(pretrained=False, train_backbone=True)
    assert any(p.requires_grad for p in model.stage8.parameters())


def test_mobilenet_keeps_the_frontend_in_eval_mode_while_training():
    model = _tiny_pretrained_model()
    model.train()
    assert not model.stage8[-1].training
    assert not model.stage16[-1].training
    assert not model.stage32[-1].training


def test_mobilenet_save_and_load_round_trip_reproduces_predictions(tmp_path):
    model = _tiny_pretrained_model()
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
    path = save_model(model, tmp_path / "mobile.pt", {"part": "unit-test"})
    reloaded, config = load_model(path)

    assert config["arch"] == "mobilenet"
    assert config["backbone"] == "mobilenet_v3_large"
    assert config["stride"] == MOBILENET_STRIDE
    assert isinstance(reloaded, MobileDensityNet)

    image = np.random.default_rng(0).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        original = model(preprocess_image(image, stride=MOBILENET_STRIDE))[0, 0].numpy()
        restored = reloaded(preprocess_image(image, stride=MOBILENET_STRIDE))[0, 0].numpy()
    assert np.allclose(original, restored, atol=1e-6)


def test_mobilenet_large_images_are_processed_in_tiles():
    model = _tiny_pretrained_model()
    image = np.zeros((600, 640, 3), dtype=np.uint8)
    density = predict_density_map(model, image, stride=MOBILENET_STRIDE,
                                  max_tile=256, overlap=64)
    assert density.shape == (75, 80)


def test_mobilenet_has_more_parameters_than_the_scratch_model():
    scratch = DensityNet(width=16)
    mobile = _tiny_pretrained_model()
    assert sum(p.numel() for p in mobile.parameters()) > 10 * sum(
        p.numel() for p in scratch.parameters()
    )


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        build_model({"arch": "transformer"})


def test_committed_scratch_checkpoint_still_loads():
    """If a from-scratch checkpoint is present, it must still load and run.

    No checkpoint is committed (the dataset is research-only, so the weights are
    regenerated by training), so this skips on a clean checkout and checks the
    checkpoint whenever a local training run has written one.
    """
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "docs" / "results" / "densitynet_part_A.pt"
    if not path.is_file():
        pytest.skip(f"no from-scratch checkpoint at {path}; train it with --arch scratch")
    model, config = load_model(path)
    assert config.get("arch", "scratch") == "scratch"
    assert sum(p.numel() for p in model.parameters()) == 30689
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert np.isfinite(predict_count(model, image))
