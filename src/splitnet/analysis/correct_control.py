"""Correct only full TEST evaluation mean-control rows; frozen decoder and accuracy rows stay intact.

Run: python -m splitnet.analysis.correct_control --results-dir results/vgg/main
No classifier or decoder weights are required.
"""
import argparse
import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch

from splitnet.data import get_cifar10
from splitnet.models.vgg import EXPERIMENT_SPLITS
from splitnet.networking.transport import checksum
from splitnet.experiments.vgg_sweep import METRICS, evaluate_mean_control, load_training_mean, save_csv, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/vgg/main"))
    parser.add_argument("--partitions", type=Path, default=Path("results/vgg/pilot/partitions.json"))
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    run_path = args.results_dir / "run.json"
    run = json.loads(run_path.read_text())
    indices = run.get("reconstruction_test_indices", list(range(run["reconstruction_samples"])))
    dataset = get_cifar10(args.data_root, train=False, download=True)
    if len(indices) != run["reconstruction_samples"] or len(set(indices)) != len(indices):
        raise ValueError("Invalid reconstruction TEST indices")
    images = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).contiguous()
    mean, provenance = load_training_mean(args.data_root, args.partitions)
    metrics = evaluate_mean_control(mean, images, run["batch_size"])
    csv_path = args.results_dir / "reconstruction_metrics.csv"
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    controls = [r for r in rows if r["decoder"] == "mean"]
    if len(controls) != 5 or {r["pool"] for r in controls} != set(EXPERIMENT_SPLITS):
        raise ValueError("Expected one mean-control row per pool")
    if any(int(r["samples"]) != len(images) for r in controls):
        raise ValueError("Control sample count differs from the saved TEST subset")
    manifest_path = args.results_dir / "control_correction.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["control_source"] != provenance or previous["test_indices"] != indices:
            raise ValueError("Existing correction has different provenance")
        if any(abs(float(r[k]) - metrics[k]) > 2e-6 for r in controls for k in METRICS):
            raise ValueError("Existing correction disagrees with recomputed control")
        print("Existing TRAIN control independently recomputed and verified; no files changed.")
        return
    # Confirm that this is the original TEST-mean result before replacing it.
    test_mean = images.float().mean(dim=0, keepdim=True).div_(255)
    old_metrics = evaluate_mean_control(test_mean, images, run["batch_size"])
    if any(abs(float(r[k]) - old_metrics[k]) > 2e-6 for r in controls for k in METRICS):
        raise ValueError("Saved control does not match the original TEST-derived procedure")
    manifest = {
        "corrected_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_reconstruction_csv_sha256": checksum(csv_path),
        "source_run_sha256": checksum(run_path),
        "original_control": {"dataset": "CIFAR-10 TEST", "metrics": old_metrics,
                             "saved_rows": [dict(r) for r in controls]},
        "control_source": provenance, "test_indices": indices,
        "corrected_metrics": metrics, "device": "cpu",
        "python": platform.python_version(), "torch": torch.__version__,
        "decoder_rows_preserved": True, "accuracy_sweep_preserved": True,
        "scope": "Control-only correction; original run timing and seed describe the original evaluation.",
    }
    before = [dict(r) for r in rows if r["decoder"] != "mean"]
    for row in controls:
        row.update(metrics)
    assert before == [r for r in rows if r["decoder"] != "mean"]
    save_csv(csv_path, rows)
    run["mean_image_control"] = provenance
    run["reconstruction_test_indices"] = indices
    run["control_correction"] = "control_correction.json"
    save_json(run_path, run)
    save_json(manifest_path, manifest)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
