"""Final CIFAR-10 TEST accuracy sweep and reconstruction evaluation.

Runs the 40-configuration accuracy sweep (5 pools × 2 precisions × 4 noise
levels) on the full CIFAR-10 test set, and evaluates frozen pilot decoders
on a TEST subset for reconstruction quality.

Usage:
    python -m splitnet.experiments.vgg_sweep --output results/vgg/main
    python -m splitnet.experiments.vgg_sweep --output results/tmp/vgg_sweep_smoke --max-samples 256 --recon-count 64
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import torch

try:
    from torchvision import __version__ as torchvision_version
except ImportError:
    torchvision_version = "not_installed"

from splitnet.data import get_cifar10
from splitnet.models.vgg import EXPERIMENT_SPLITS, POOL_INDICES, load_model
from splitnet.attacks.reconstruction import ReconstructionDecoder, image_metrics, transmit
from splitnet.networking.transport import SAMPLE_SHAPES, checksum, preprocess

PRECISIONS = ("fp32", "fp16")
SEED = 404
METRICS = ("mse", "psnr_db", "ssim")


def save_json(path, content):
    """Atomically write JSON via a temporary file."""
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def save_csv(path, rows):
    """Write a list of dicts as a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def normal_like(activation, generator):
    """Sample standard-normal noise matching the activation shape."""
    return torch.randn(activation.shape, generator=generator).to(activation.device)


def load_pilot_config(path):
    """Load calibration scales, selected noise levels, and decoder width
    from the pilot run metadata (results/vgg/pilot/run.json)."""
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    scales = config["calibration_std"]
    levels = config["selected_alphas"]
    width = config["decoder_width"]
    return scales, levels, width


def load_training_mean(data_root, partitions_path):
    """Build an input-independent control from the frozen decoder TRAIN indices."""
    with open(partitions_path, encoding="utf-8") as stream:
        partitions = json.load(stream)
    if partitions["dataset"] != "CIFAR-10 TRAIN":
        raise ValueError("Mean-image control requires CIFAR-10 TRAIN partitions")
    dataset = get_cifar10(data_root, train=True, download=True)
    indices = partitions["indices"]["decoder_train"]
    if (not indices or len(set(indices)) != len(indices)
            or any(type(i) is not int or i < 0 or i >= len(dataset) for i in indices)):
        raise ValueError("Invalid decoder_train indices")
    train = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).contiguous()
    mean_image = train.float().mean(dim=0, keepdim=True).div_(255)
    provenance = {
        "dataset": "CIFAR-10 TRAIN", "partition": "decoder_train",
        "samples": len(indices), "partitions_path": str(partitions_path),
        "partitions_sha256": checksum(partitions_path),
        "indices_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
    }
    return mean_image, provenance


@torch.inference_mode()
def evaluate_mean_control(mean_image, images, batch_size=128):
    """Score a fixed TRAIN mean on TEST; never fit anything on TEST."""
    if len(images) < 1 or batch_size < 1:
        raise ValueError("Non-empty images and positive batch size required")
    batches = []
    for batch in images.split(batch_size):
        target = batch.float().div(255)
        batches.append(image_metrics(mean_image.expand_as(target), target))
    return dict(zip(METRICS, torch.cat(batches).mean(0).tolist()))


def load_decoder(pool, name, decoder_dir, width):
    """Load a frozen reconstruction pilot decoder from its saved state dict."""
    shape = SAMPLE_SHAPES[pool]
    decoder = ReconstructionDecoder(shape, width)
    path = Path(decoder_dir) / f"{pool}_{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing decoder checkpoint: {path}\n"
            "Ensure you have the reconstruction pilot decoder weights in the decoder directory."
        )
    decoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return decoder.eval()


@torch.inference_mode()
def accuracy_sweep(model, images, labels, scales, levels, device, batch_size):
    """Evaluate 5 pools × 2 precisions × 4 noise levels on TEST images.

    Returns the clean full-model correct count and a list of 40 result dicts.
    Noise draws are paired across (precision, alpha) within each pool and batch
    for consistent comparisons.
    """
    clean_correct = 0
    for batch, targets in zip(images.split(batch_size), labels.split(batch_size)):
        logits = model(preprocess(batch.to(device)))
        clean_correct += int((logits.argmax(1).cpu() == targets).sum())

    rows = []
    for pool_index, pool in enumerate(EXPERIMENT_SPLITS):
        counts = {(p, a): 0 for p in PRECISIONS for a in levels}
        generator = torch.Generator().manual_seed(SEED + 100 + pool_index)
        for batch, targets in zip(images.split(batch_size), labels.split(batch_size)):
            activation = model.edge(preprocess(batch.to(device)), pool)
            noise = normal_like(activation, generator)
            for precision, alpha in counts:
                received = transmit(activation, scales[pool], alpha, precision, noise=noise)
                prediction = model.cloud(received, pool).argmax(1).cpu()
                counts[precision, alpha] += int((prediction == targets).sum())
        for (precision, alpha), matched in counts.items():
            rows.append({
                "pool": pool, "precision": precision, "alpha": alpha,
                "sigma": alpha * scales[pool],
                "correct": matched, "samples": len(labels),
                "accuracy": matched / len(labels),
                "drop_pp": 100 * (clean_correct - matched) / len(labels),
            })
        print(f"Accuracy sweep: completed {pool}", flush=True)

    return clean_correct, rows


@torch.inference_mode()
def reconstruction_eval(model, decoder_dir, width, images, scales, levels,
                        device, batch_size, seed, *, mean_image):
    """Evaluate frozen pilot decoders on TEST images at all five pools.

    Uses the same evaluation conditions as the pilot (mean-image control, clean
    decoder at alpha=0, noise-aware decoder at positive alphas) but on TEST
    images that the decoders have never seen.
    """
    all_rows = []
    all_previews = {}

    # Caller supplies the fixed TRAIN-derived control, independent of TEST.

    for pool_index, pool in enumerate(EXPERIMENT_SPLITS):
        print(f"Reconstruction: processing {pool}", flush=True)

        # Load frozen decoders trained in the pilot on TRAIN data
        decoders = {
            "clean": load_decoder(pool, "clean", decoder_dir, width).to(device),
            "noise_aware": load_decoder(pool, "noise_aware", decoder_dir, width).to(device),
        }

        # Cache activations to avoid recomputing per condition
        cached = torch.cat([
            model.edge(preprocess(batch.to(device)), pool).cpu()
            for batch in images.split(batch_size)
        ])

        scale = scales[pool]
        eval_seed = seed + 1000 + 10 * pool_index

        # Evaluation conditions: mean control + clean@0 + noise_aware@positive levels
        conditions = [("mean", "none", 0.0)] + [
            ("clean" if alpha == 0 else "noise_aware", precision, alpha)
            for alpha in levels for precision in PRECISIONS
        ]

        totals = {case: [] for case in conditions}
        previews = {}
        generator = torch.Generator().manual_seed(eval_seed)

        for offset, (batch, target) in enumerate(
            zip(cached.split(batch_size), images.split(batch_size))
        ):
            batch = batch.to(device)
            target = target.to(device).float().div_(255)
            noise = normal_like(batch, generator)

            for case in conditions:
                name, precision, alpha = case
                if name == "mean":
                    prediction = mean_image.to(device).expand_as(target)
                else:
                    prediction = decoders[name](
                        transmit(batch, scale, alpha, precision, noise=noise), alpha
                    )
                totals[case].append(image_metrics(prediction, target).cpu())
                if offset == 0:
                    previews[case] = prediction[:4].cpu()

        rows = []
        for (name, precision, alpha), batches in totals.items():
            values = torch.cat(batches)
            if not torch.isfinite(values).all():
                raise RuntimeError(f"Non-finite reconstruction metrics at {pool}")
            rows.append({
                "pool": pool, "decoder": name, "precision": precision,
                "alpha": alpha, "sigma": alpha * scale,
                "samples": len(values),
                **dict(zip(METRICS, values.mean(0).tolist())),
            })

        all_rows.extend(rows)
        all_previews[pool] = previews

        # Free device memory
        for d in decoders.values():
            d.cpu()

        print(f"Reconstruction: completed {pool} on {len(images)} images", flush=True)

    return all_rows, all_previews


def save_example_grids(output_dir, images, all_previews, max_alpha):
    """Save side-by-side reconstruction example grids for each pool."""
    if not HAS_PIL:
        print("PIL is not installed on this machine; skipping image grid PNG export. Reconstruction metrics are saved.")
        return
    for pool, previews in all_previews.items():
        columns = ("Original TEST", "TRAIN mean", "Clean FP16",
                   f"Noisy FP16 (alpha {max_alpha:g})")
        grid_images = (
            images[:4].float().div(255),
            previews["mean", "none", 0.0],
            previews["clean", "fp16", 0.0],
            previews["noise_aware", "fp16", max_alpha],
        )
        tile, col_width, row_height = 96, 168, 108
        n_rows = min(4, len(grid_images[0]))
        canvas = Image.new(
            "RGB",
            (len(columns) * col_width, 30 + n_rows * row_height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for col, (label, group) in enumerate(zip(columns, grid_images)):
            x = col * col_width + (col_width - tile) // 2
            draw.text(
                (col * col_width + col_width // 2, 12), label,
                fill="black", anchor="mt",
            )
            for row, tensor in enumerate(group[:n_rows]):
                pixels = (
                    tensor.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                )
                canvas.paste(
                    Image.fromarray(pixels).resize(
                        (tile, tile), Image.Resampling.NEAREST
                    ),
                    (x, 30 + row * row_height),
                )
        canvas.save(output_dir / f"{pool}_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/vgg11_bn.pt"),
    )
    parser.add_argument(
        "--decoder-dir", type=Path, default=Path("checkpoints/vgg_reconstruction"),
        help="Directory containing frozen reconstruction pilot decoder weights",
    )
    parser.add_argument(
        "--pilot-run", type=Path, default=Path("results/vgg/pilot/run.json"),
        help="reconstruction pilot run.json with calibration scales and selected noise levels",
    )
    parser.add_argument("--output", type=Path, default=Path("results/vgg/main"))
    parser.add_argument("--pilot-partitions", type=Path,
                        default=Path("results/vgg/pilot/partitions.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="0 = full 10,000-image TEST set",
    )
    parser.add_argument(
        "--recon-count", type=int, default=512,
        help="Number of TEST images for reconstruction evaluation",
    )
    args = parser.parse_args()

    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and threads must be positive")
    if args.recon_count < 1:
        parser.error("Reconstruction count must be positive")

    # Deterministic execution
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    started = time.perf_counter()

    # Load model and frozen reconstruction pilot configuration
    model = load_model(args.checkpoint, device)
    scales, levels, width = load_pilot_config(args.pilot_run)
    print(
        f"Loaded model and reconstruction pilot config: levels={levels}, width={width}",
        flush=True,
    )

    # Load CIFAR-10 TEST
    dataset = get_cifar10(args.data_root, train=False, download=True)
    n_samples = (
        len(dataset) if args.max_samples == 0
        else min(args.max_samples, len(dataset))
    )
    all_images = (
        torch.from_numpy(dataset.data[:n_samples])
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    all_labels = torch.tensor(dataset.targets[:n_samples])
    print(f"Loaded {n_samples} CIFAR-10 TEST images", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)

    # --- 1. Accuracy sweep on all TEST images ---
    clean_correct, accuracy_rows = accuracy_sweep(
        model, all_images, all_labels, scales, levels, device, args.batch_size,
    )
    save_csv(args.output / "accuracy_sweep.csv", accuracy_rows)
    print(
        f"Accuracy sweep complete: {clean_correct}/{n_samples} clean correct "
        f"({100 * clean_correct / n_samples:.2f}%)",
        flush=True,
    )

    # --- 2. Reconstruction evaluation on a TEST subset ---
    recon_count = min(args.recon_count, n_samples)
    recon_images = all_images[:recon_count]
    mean_image, mean_provenance = load_training_mean(args.data_root, args.pilot_partitions)

    recon_rows, all_previews = reconstruction_eval(
        model, args.decoder_dir, width, recon_images,
        scales, levels, device, args.batch_size, SEED, mean_image=mean_image,
    )
    save_csv(args.output / "reconstruction_metrics.csv", recon_rows)
    save_example_grids(args.output, recon_images, all_previews, levels[-1])
    print(
        f"Reconstruction evaluation complete on {recon_count} TEST images",
        flush=True,
    )

    # --- 3. Save run metadata ---
    metadata = {
        "checkpoint_sha256": checksum(args.checkpoint),
        "seed": SEED,
        "device": str(device),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "dataset": "CIFAR-10 TEST",
        "accuracy_samples": n_samples,
        "reconstruction_samples": recon_count,
        "reconstruction_test_indices": list(range(recon_count)),
        "mean_image_control": mean_provenance,
        "pilot_run": str(args.pilot_run),
        "decoder_dir": str(args.decoder_dir),
        "decoder_width": width,
        "calibration_std": scales,
        "selected_alphas": levels,
        "clean_correct": clean_correct,
        "clean_accuracy": clean_correct / n_samples,
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_json(args.output / "run.json", metadata)
    print(f"Saved full TEST evaluation results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
