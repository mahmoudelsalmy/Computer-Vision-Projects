"""Model checkpoint round-trip and inference-contract tests."""

import os

import pytest
import torch

from model import build_model, load_model, save_model


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "model.pt"
    torch.manual_seed(0)
    model = build_model(num_classes=2, pretrained=False)
    model.eval()
    meta = {"num_classes": 2, "class_names": ["NORMAL", "PNEUMONIA"], "image_size": 32, "arch": "resnet18"}
    save_model(str(path), model, meta)
    return path, model, meta


def test_build_model_returns_two_logits():
    model = build_model(num_classes=2, pretrained=False)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 2)


def test_round_trip_preserves_predictions(saved):
    path, original, meta = saved
    restored, restored_meta = load_model(str(path))
    assert restored_meta["class_names"] == meta["class_names"]
    assert restored_meta["image_size"] == meta["image_size"]
    assert restored_meta["num_classes"] == 2

    torch.manual_seed(1)
    batch = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        before = original(batch)
        after = restored(batch)
    assert torch.allclose(before, after, atol=1e-6)


def test_round_trip_preserves_every_parameter(saved):
    path, original, _ = saved
    restored, _ = load_model(str(path))
    original_state = original.state_dict()
    restored_state = restored.state_dict()
    assert set(original_state) == set(restored_state)
    for name, tensor in original_state.items():
        assert torch.equal(tensor, restored_state[name]), name


def test_loaded_model_is_in_eval_mode(saved):
    path, _, _ = saved
    restored, _ = load_model(str(path))
    assert restored.training is False


def test_checkpoint_file_is_written(tmp_path):
    path = tmp_path / "nested" / "model.pt"
    model = build_model(num_classes=2, pretrained=False)
    returned = save_model(str(path), model, {"num_classes": 2})
    assert os.path.exists(returned)
    assert os.path.getsize(returned) > 0


def test_unknown_checkpoint_version_is_rejected(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"version": 0, "state_dict": {}, "meta": {}}, path)
    with pytest.raises(ValueError):
        load_model(str(path))
