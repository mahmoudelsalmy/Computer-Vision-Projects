"""Classifier save and load round-trip."""

from __future__ import annotations

import numpy as np
import torch

from src import model as model_lib
from src import train as train_lib


def test_forward_output_shape():
    net = model_lib.SmallFaceNet(input_size=64)
    logits = net(torch.zeros(2, 3, 64, 64))
    assert logits.shape == (2, 2)


def test_parameter_count_is_small():
    net = model_lib.SmallFaceNet(input_size=64)
    assert sum(p.numel() for p in net.parameters()) < 400_000


def test_save_load_round_trip(tmp_path):
    torch.manual_seed(0)
    net = model_lib.SmallFaceNet(input_size=64)
    path = str(tmp_path / "model.pt")
    model_lib.save_checkpoint(net, path, net.config(), {"note": "round-trip"})

    loaded, config, meta = model_lib.load_checkpoint(path)
    assert config["input_size"] == 64
    assert meta["note"] == "round-trip"

    probe = torch.randn(3, 3, 64, 64)
    net.eval()
    with torch.no_grad():
        expected = net(probe)
        actual = loaded(probe)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_robust_training_augmentation_is_deterministic_and_preserves_shape():
    images = np.random.default_rng(4).integers(0, 256, (3, 96, 96, 3), dtype=np.uint8)
    index = np.arange(3)
    first = train_lib._batch_tensor(
        images, index, True, torch.Generator().manual_seed(9), 64,
        robust_augment=True,
    )
    second = train_lib._batch_tensor(
        images, index, True, torch.Generator().manual_seed(9), 64,
        robust_augment=True,
    )
    assert first.shape == (3, 3, 64, 64)
    assert torch.allclose(first, second)
    assert torch.isfinite(first).all()


def test_predict_batch_returns_probabilities():
    net = model_lib.SmallFaceNet(input_size=64)
    probabilities = model_lib.predict_batch(net, torch.randn(5, 3, 64, 64))
    assert probabilities.shape == (5,)
    assert float(probabilities.min()) >= 0.0 and float(probabilities.max()) <= 1.0


def test_missing_checkpoint_raises(tmp_path):
    try:
        model_lib.load_checkpoint(str(tmp_path / "absent.pt"))
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")
