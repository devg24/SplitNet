"""Unit tests for the full TEST evaluation runner and figure generator.

All tests use randomly initialized models and synthetic data —
no checkpoint, GPU, or CIFAR-10 download required.
"""
import json
import tempfile
from pathlib import Path

import torch

from splitnet.models.vgg import CifarVGG11BN, EXPERIMENT_SPLITS
from splitnet.attacks.reconstruction import ReconstructionDecoder
from splitnet.networking.transport import SAMPLE_SHAPES
from splitnet.experiments.vgg_sweep import (
    accuracy_sweep, load_decoder, load_pilot_config, normal_like,
)


def _dummy_scales():
    return {pool: 1.0 for pool in EXPERIMENT_SPLITS}


def _dummy_levels():
    return [0.0, 0.05, 0.20, 0.50]


def test_accuracy_sweep_produces_40_rows():
    """The sweep must cover all 5 pools × 2 precisions × 4 levels = 40 rows."""
    torch.manual_seed(0)
    model = CifarVGG11BN().eval()

    images = torch.randint(0, 255, (8, 3, 32, 32), dtype=torch.uint8)
    labels = torch.zeros(8, dtype=torch.long)

    clean_correct, rows = accuracy_sweep(
        model, images, labels, _dummy_scales(), _dummy_levels(),
        torch.device("cpu"), batch_size=4,
    )

    assert len(rows) == 40, f"Expected 40 rows, got {len(rows)}"
    assert 0 <= clean_correct <= 8

    # Verify every combination is present
    combos = {(r["pool"], r["precision"], r["alpha"]) for r in rows}
    expected = {
        (p, pr, a)
        for p in EXPERIMENT_SPLITS
        for pr in ("fp32", "fp16")
        for a in _dummy_levels()
    }
    assert combos == expected

    # Verify fields
    for row in rows:
        assert row["samples"] == 8
        assert 0 <= row["correct"] <= 8
        assert 0 <= row["accuracy"] <= 1
        assert "drop_pp" in row
        assert "sigma" in row


def test_accuracy_sweep_clean_matches_full_model():
    """At alpha=0 FP32, split accuracy must equal clean full-model accuracy."""
    torch.manual_seed(1)
    model = CifarVGG11BN().eval()
    images = torch.randint(0, 255, (16, 3, 32, 32), dtype=torch.uint8)
    labels = torch.zeros(16, dtype=torch.long)

    clean_correct, rows = accuracy_sweep(
        model, images, labels, _dummy_scales(), _dummy_levels(),
        torch.device("cpu"), batch_size=8,
    )

    for row in rows:
        if row["alpha"] == 0.0 and row["precision"] == "fp32":
            assert row["correct"] == clean_correct, (
                f"FP32 at alpha=0 should match full model: "
                f"{row['correct']} != {clean_correct} at {row['pool']}"
            )


def test_load_decoder_roundtrip():
    """A decoder saved and reloaded must produce finite outputs."""
    shape = SAMPLE_SHAPES["pool3"]
    width = 24

    torch.manual_seed(42)
    original = ReconstructionDecoder(shape, width).eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "pool3_clean.pt"
        torch.save(original.state_dict(), path)

        loaded = load_decoder("pool3", "clean", tmpdir, width)

    assert sum(p.numel() for p in loaded.parameters()) == sum(
        p.numel() for p in original.parameters()
    )

    x = torch.randn(2, *shape)
    with torch.no_grad():
        out = loaded(x, 0.0)
    assert out.shape == (2, 3, 32, 32)
    assert torch.isfinite(out).all()

    # Verify weights match
    with torch.no_grad():
        ref = original(x, 0.0)
    torch.testing.assert_close(out, ref)


def test_load_decoder_all_pools():
    """Verify a decoder can be saved and loaded for every pool shape."""
    width = 24
    for pool in EXPERIMENT_SPLITS:
        shape = SAMPLE_SHAPES[pool]
        torch.manual_seed(0)
        decoder = ReconstructionDecoder(shape, width).eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / f"{pool}_noise_aware.pt"
            torch.save(decoder.state_dict(), path)
            loaded = load_decoder(pool, "noise_aware", tmpdir, width)

        x = torch.randn(1, *shape)
        with torch.no_grad():
            out = loaded(x, 0.5)
        assert out.shape == (1, 3, 32, 32), f"Wrong shape for {pool}"
        assert torch.isfinite(out).all(), f"Non-finite output for {pool}"


def test_load_pilot_config():
    """Config loader must extract scales, levels, and width correctly."""
    config = {
        "calibration_std": {
            "pool1": 0.042, "pool2": 0.025, "pool3": 0.018,
            "pool4": 0.015, "pool5": 0.109,
        },
        "selected_alphas": [0.0, 0.05, 0.20, 0.50],
        "decoder_width": 24,
        "extra_field": "should be ignored",
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(config, f)
        path = f.name

    scales, levels, width = load_pilot_config(path)

    assert scales == config["calibration_std"]
    assert levels == [0.0, 0.05, 0.20, 0.50]
    assert width == 24
    Path(path).unlink()


def test_normal_like_shape_and_seed():
    """Noise tensor must match activation shape and be seed-reproducible."""
    activation = torch.randn(4, 64, 16, 16)

    g1 = torch.Generator().manual_seed(123)
    n1 = normal_like(activation, g1)
    assert n1.shape == activation.shape

    g2 = torch.Generator().manual_seed(123)
    n2 = normal_like(activation, g2)
    torch.testing.assert_close(n1, n2)

    g3 = torch.Generator().manual_seed(456)
    n3 = normal_like(activation, g3)
    assert not torch.allclose(n1, n3)


def test_mean_control_uses_only_saved_train_partition(tmp_path, monkeypatch):
    import numpy as np
    import splitnet.experiments.vgg_sweep as sweep
    train_data = np.stack([np.full((32, 32, 3), v, dtype=np.uint8)
                           for v in (0, 60, 120, 255)])
    calls = []
    class Dataset:
        data = train_data
        def __len__(self):
            return len(self.data)
    def loader(root, *, train, download):
        calls.append(train)
        assert train is True
        return Dataset()
    monkeypatch.setattr(sweep, "get_cifar10", loader)
    partitions = tmp_path / "partitions.json"
    partitions.write_text(json.dumps({"dataset": "CIFAR-10 TRAIN",
                                      "indices": {"decoder_train": [1, 2]}}))
    mean, source = sweep.load_training_mean("unused", partitions)
    torch.testing.assert_close(mean, torch.full((1, 3, 32, 32), 90 / 255))
    assert source["partition"] == "decoder_train" and source["samples"] == 2
    assert source["dataset"] == "CIFAR-10 TRAIN"
    original = mean.clone()
    for value in (0, 255):
        test = torch.full((3, 3, 32, 32), value, dtype=torch.uint8)
        metrics = sweep.evaluate_mean_control(mean, test, batch_size=2)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
        expected = sweep.image_metrics(mean.expand(3, -1, -1, -1), test.float() / 255).mean(0)
        torch.testing.assert_close(torch.tensor(list(metrics.values())), expected)
        torch.testing.assert_close(mean, original)
    assert calls == [True]


def test_mean_control_rejects_test_partition(tmp_path):
    import pytest
    from splitnet.experiments.vgg_sweep import load_training_mean
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps({"dataset": "CIFAR-10 TEST", "indices": {"decoder_train": [0]}}))
    with pytest.raises(ValueError, match="TRAIN"):
        load_training_mean("unused", path)
