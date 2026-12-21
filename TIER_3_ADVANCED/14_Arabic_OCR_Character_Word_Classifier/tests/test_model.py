import numpy as np
import pytest
import torch

from src.dataset import NUM_CLASSES, class_mapping
from src.model import ArabicCharCNN, load_model, save_checkpoint
from src.pipeline import predict_crops


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    net = ArabicCharCNN(num_classes=NUM_CLASSES)
    net.eval()
    return net


def test_model_output_shape(model):
    logits = model(torch.zeros(4, 1, 32, 32))
    assert logits.shape == (4, NUM_CLASSES)
    assert torch.isfinite(logits).all()


def test_save_and_load_round_trip(model, tmp_path):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, meta={"note": "unit test"})
    assert path.is_file()

    loaded, classes = load_model(path)
    assert len(classes) == NUM_CLASSES
    assert classes == class_mapping()
    assert loaded.training is False

    probe = torch.rand(3, 1, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = model(probe)
        actual = loaded(probe)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_load_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.pt")


def test_save_creates_parent_directory(model, tmp_path):
    path = tmp_path / "nested" / "dir" / "model.pt"
    save_checkpoint(path, model)
    assert path.is_file()


def test_predict_crops_returns_class_consistent_with_argmax(model):
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (32, 32), dtype=np.uint8) for _ in range(5)]
    classes = class_mapping()
    results = predict_crops(crops, model, classes)

    assert len(results) == 5
    batch = torch.from_numpy(np.stack([c.astype(np.float32) / 255.0 for c in crops])[:, None])
    with torch.no_grad():
        logits = model(batch)
    for row, result in enumerate(results):
        assert set(result) == {"index", "label", "char", "name", "confidence"}
        assert result["index"] == int(logits[row].argmax())
        assert result["label"] == classes[result["index"]]["label"]
        assert result["char"] == classes[result["index"]]["char"]
        assert 0.0 <= result["confidence"] <= 1.0


def test_predict_crops_empty_list(model):
    assert predict_crops([], model, class_mapping()) == []
