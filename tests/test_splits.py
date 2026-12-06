import torch
from torch import nn

from splitnet.models.vgg import CifarVGG11BN, EXPERIMENT_SPLITS, POOL_INDICES


def test_architecture_and_pool_indices():
    model = CifarVGG11BN().eval()
    assert sum(p.numel() for p in model.parameters()) == 28_149_514
    assert [i for i, layer in enumerate(model.features) if isinstance(layer, nn.MaxPool2d)] == [3, 7, 14, 21, 28]
    assert [POOL_INDICES[pool] for pool in EXPERIMENT_SPLITS] == [3, 7, 14, 21, 28]


def test_clean_split_matches_unsplit():
    torch.manual_seed(0)
    model = CifarVGG11BN().eval()
    x = torch.randn(1, 3, 32, 32)
    expected_shapes = {
        "pool1": (64, 16, 16),
        "pool2": (128, 8, 8),
        "pool3": (256, 4, 4),
        "pool4": (512, 2, 2),
        "pool5": (512, 1, 1),
    }
    with torch.inference_mode():
        ref = model(x)
        assert ref.shape == (1, 10)
        for pool, shape in expected_shapes.items():
            intermediate = model.edge(x, pool)
            assert tuple(intermediate.shape[1:]) == shape
            actual = model.cloud(intermediate, pool)
            torch.testing.assert_close(ref, actual, rtol=1e-6, atol=1e-6)
            received = intermediate.to(torch.float16).to(torch.float32)
            logits = model.cloud(received, pool)
            assert logits.shape == (1, 10) and torch.isfinite(logits).all()


def test_evaluation_counts_every_batch_and_partial_batch():
    from splitnet.experiments.vgg_baseline import evaluate
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(4)
    model = CifarVGG11BN().eval()
    images = torch.randn(3, 3, 32, 32)
    with torch.inference_mode():
        labels = model(images).argmax(dim=1)
    labels = labels.clone()
    labels[-1] = (labels[-1] + 1) % 10
    result = evaluate(model, DataLoader(TensorDataset(images, labels), batch_size=2),
                      torch.device('cpu'), progress_every=0)
    assert result['n_evaluated'] == 3
    assert result['correct'] == 2
    for entry in result['splits'].values():
        assert entry['n_evaluated'] == 3
        assert entry['fp32_correct'] == 2
        assert entry['fp32_prediction_disagreements'] == 0
        assert 0 <= entry['fp16_correct'] <= 3
        assert entry['fp16_accuracy'] == entry['fp16_correct'] / 3
        assert entry['fp16_payload_bytes_per_image'] * 2 == entry['fp32_payload_bytes_per_image']
