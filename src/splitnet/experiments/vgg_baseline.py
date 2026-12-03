"""Baseline acceptance test: pretrained CIFAR-10 accuracy + split equivalence.

Example:
    python -m splitnet.experiments.vgg_baseline --checkpoint checkpoints/vgg11_bn.pt --max-samples 256
    python -m splitnet.experiments.vgg_baseline --checkpoint checkpoints/vgg11_bn.pt
"""

import argparse
import hashlib
import json
import platform
import time

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

try:
    import torchvision
    from torchvision import datasets, transforms
    torchvision_version = torchvision.__version__
except ImportError:
    torchvision = None
    datasets = None
    transforms = None
    torchvision_version = "not_installed"

from splitnet.models.vgg import EXPERIMENT_SPLITS, POOL_INDICES, load_model
from splitnet.networking.transport import MEAN, STD, checksum


@torch.inference_mode()
def evaluate(model, loader, device, progress_every=10):
    """Compare every example at every split, with FP32 cloud computation."""
    model.eval()
    split_report = {}
    correct = total = 0
    for batch_index, (batch_x, batch_y) in enumerate(loader):
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        reference = model(batch_x)
        predictions = reference.argmax(dim=1)
        correct += (predictions == batch_y).sum().item()
        total += batch_y.numel()
        for pool in EXPERIMENT_SPLITS:
            activation = model.edge(batch_x, pool)
            recombined = model.cloud(activation, pool)
            max_diff = (reference - recombined).abs().max().item()
            if not torch.allclose(reference, recombined, rtol=1e-6, atol=1e-6):
                raise AssertionError(f"FP32 split mismatch at {pool}: max diff={max_diff}")
            after_fp16 = model.cloud(activation.to(torch.float16).to(torch.float32), pool)
            if not torch.isfinite(after_fp16).all():
                raise AssertionError(f"Non-finite FP16 transmission logits at {pool}")
            half_predictions = after_fp16.argmax(dim=1)
            entry = split_report.setdefault(pool, {
                "feature_index_zero_based": POOL_INDICES[pool],
                "activation_shape_per_image": list(activation.shape[1:]),
                "fp32_payload_bytes_per_image": activation[0].numel() * 4,
                "fp16_payload_bytes_per_image": activation[0].numel() * 2,
                "max_abs_logit_diff_fp32_split": 0.0,
                "max_abs_logit_diff_fp16_transmission": 0.0,
                "fp32_correct": 0, "fp16_correct": 0,
                "fp32_prediction_disagreements": 0,
                "fp16_prediction_disagreements": 0,
            })
            entry["max_abs_logit_diff_fp32_split"] = max(entry["max_abs_logit_diff_fp32_split"], max_diff)
            entry["max_abs_logit_diff_fp16_transmission"] = max(
                entry["max_abs_logit_diff_fp16_transmission"], (reference-after_fp16).abs().max().item())
            entry["fp32_correct"] += (recombined.argmax(dim=1) == batch_y).sum().item()
            entry["fp16_correct"] += (half_predictions == batch_y).sum().item()
            entry["fp32_prediction_disagreements"] += (recombined.argmax(dim=1) != predictions).sum().item()
            entry["fp16_prediction_disagreements"] += (half_predictions != predictions).sum().item()
        if progress_every and (batch_index + 1) % progress_every == 0:
            print(f"Evaluated {total:,} images; clean accuracy={100*correct/total:.2f}%", flush=True)
    if not total:
        raise ValueError("Evaluation dataset is empty")
    for entry in split_report.values():
        entry["n_evaluated"] = total
        entry["fp32_accuracy"] = entry["fp32_correct"] / total
        entry["fp16_accuracy"] = entry["fp16_correct"] / total
        entry["fp16_accuracy_drop_percentage_points"] = 100 * (correct - entry["fp16_correct"]) / total
    return {"n_evaluated": total, "correct": correct, "accuracy": correct/total, "splits": split_report}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/vgg11_bn.pt")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output", default="results/vgg/baseline/baseline.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full 10,000-image test set")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_samples < 0:
        parser.error("batch-size must be positive and max-samples must be nonnegative")

    torch.manual_seed(0)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    checkpoint = Path(args.checkpoint)
    model = load_model(checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 28_149_514:
        raise RuntimeError(f"Unexpected parameter count: {n_params}")
    print(f"Model loaded: {n_params:,} parameters; running on {device}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=transform)
    if args.max_samples > 0:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    started = time.perf_counter()
    metrics = evaluate(model, loader, device)
    total = metrics["n_evaluated"]
    accuracy = metrics["accuracy"]
    print(f"Accuracy: {100*accuracy:.2f}% on {total:,} CIFAR-10 TEST images")

    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checksum(checkpoint),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "batch_size": args.batch_size,
        "cpu_threads": torch.get_num_threads(),
        "evaluation_elapsed_seconds": time.perf_counter() - started,
        "checkpoint_source": "https://github.com/huyvnphan/PyTorch_CIFAR10",
        "split_comparison_tolerance": {"rtol": 1e-6, "atol": 1e-6},
        "device": str(device),
        "seed": 0,
        "model": "CIFAR10 VGG11-BN (huyvnphan-compatible)",
        "n_parameters": n_params,
        "dataset": "CIFAR-10 test set",
        "n_evaluated": total,
        "correct": metrics["correct"],
        "accuracy": accuracy,
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "splits": metrics["splits"],
        "raw_rgb_uint8_bytes_per_image": 3 * 32 * 32,
        "note": "Tensor payload sizes omit framing/serialization/network headers.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
