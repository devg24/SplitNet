"""Run the activation-noise pilot and held-out CIFAR-10 reconstruction evaluation."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import torch
from torch import nn

try:
    from torchvision import __version__ as torchvision_version
except ImportError:
    torchvision_version = "not_installed"

from splitnet.data import get_cifar10
from splitnet.models.vgg import EXPERIMENT_SPLITS, POOL_INDICES, load_model
from splitnet.attacks.reconstruction import ReconstructionDecoder, image_metrics, noise_levels, transmit
from splitnet.networking.transport import SAMPLE_SHAPES, checksum, preprocess

PRECISIONS = ("fp32", "fp16")
CANDIDATES = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
SEED = 303
METRICS = ("mse", "psnr_db", "ssim")


def save_json(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_partitions(total, counts):
    order = torch.randperm(total, generator=torch.Generator().manual_seed(SEED))
    return {name: indices.tolist() for name, indices in zip(counts, order[:sum(counts.values())].split(list(counts.values())))}


def examples(dataset, indices):
    images = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([dataset.targets[index] for index in indices])
    return images, labels


def normal_like(activation, generator):
    return torch.randn(activation.shape, generator=generator).to(activation.device)


@torch.inference_mode()
def noise_pilot(model, calibration, validation, labels, device, batch_size):
    scales = {}
    correct = 0
    for images, targets in zip(validation.split(batch_size), labels.split(batch_size)):
        logits = model(preprocess(images.to(device)))
        correct += int((logits.argmax(1).cpu() == targets).sum())
    rows = []
    for pool_index, pool in enumerate(EXPERIMENT_SPLITS):
        total = squares = elements = 0
        for images in calibration.split(batch_size):
            activation = model.edge(preprocess(images.to(device)), pool).cpu().double()
            total += activation.sum().item()
            squares += activation.square().sum().item()
            elements += activation.numel()
        scale = (squares / elements - (total / elements)**2)**0.5
        scales[pool] = scale
        counts = {(precision, alpha): 0 for precision in PRECISIONS for alpha in CANDIDATES}
        generator = torch.Generator().manual_seed(SEED + 100 + pool_index)
        for images, targets in zip(validation.split(batch_size), labels.split(batch_size)):
            activation = model.edge(preprocess(images.to(device)), pool)
            noise = normal_like(activation, generator)
            for precision, alpha in counts:
                received = transmit(activation, scale, alpha, precision, noise=noise)
                prediction = model.cloud(received, pool).argmax(1).cpu()
                counts[precision, alpha] += int((prediction == targets).sum())
        for (precision, alpha), matched in counts.items():
            rows.append({
                "pool": pool, "precision": precision, "alpha": alpha, "sigma": alpha * scale,
                "correct": matched, "samples": len(labels), "accuracy": matched / len(labels),
                "drop_pp": 100 * (correct - matched) / len(labels),
            })
        print(f"Calibrated and measured {pool} at {len(CANDIDATES)} levels in both precisions", flush=True)
    return scales, correct, rows


@torch.no_grad()
def activations(model, pool, images, device, batch_size):
    return torch.cat([
        model.edge(preprocess(batch.to(device)), pool).cpu()
        for batch in images.split(batch_size)
    ])


@torch.no_grad()
def reconstruction_loss(decoder, cached, images, scale, levels, batch_size, device, seed):
    decoder.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for batch, target in zip(cached.split(batch_size), images.split(batch_size)):
        batch = batch.to(device)
        target = target.to(device).float().div_(255)
        noise = normal_like(batch, generator) if any(levels) else None
        for alpha in levels:
            for precision in PRECISIONS:
                predicted = decoder(transmit(batch, scale, alpha, precision, noise=noise), alpha)
                total += nn.functional.mse_loss(predicted, target).item() * len(batch)
    return total / (len(images) * len(levels) * len(PRECISIONS))


def fit_decoder(pool, train, train_images, tune, tune_images, scale, levels, args, device, seed):
    torch.manual_seed(seed)
    decoder = ReconstructionDecoder(SAMPLE_SHAPES[pool], args.width).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.001)
    order_rng = torch.Generator().manual_seed(seed + 1)
    noise_rng = torch.Generator().manual_seed(seed + 2)
    schedule = [(alpha, precision) for alpha in levels for precision in PRECISIONS]
    history = []
    best_loss = float("inf")
    step = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        decoder.train()
        loss_sum = 0.0
        for indices in torch.randperm(len(train), generator=order_rng).split(args.batch_size):
            alpha, precision = schedule[step % len(schedule)]
            batch = train[indices].to(device)
            targets = train_images[indices].to(device).float().div_(255)
            noise = normal_like(batch, noise_rng) if alpha else None
            prediction = decoder(transmit(batch, scale, alpha, precision, noise=noise), alpha)
            loss = nn.functional.mse_loss(prediction, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
            step += 1
        tune_loss = reconstruction_loss(
            decoder, tune, tune_images, scale, levels, args.batch_size, device, seed + 3
        )
        history.append({"epoch": epoch, "training_mse": loss_sum / len(train), "tuning_mse": tune_loss})
        if not (torch.isfinite(torch.tensor([loss_sum, tune_loss])).all()):
            raise RuntimeError(f"{pool}: non-finite training or tuning loss")
        if tune_loss < best_loss:
            best_loss = tune_loss
            best_epoch = epoch
            best_weights = {name: value.detach().cpu().clone() for name, value in decoder.state_dict().items()}
    decoder.load_state_dict(best_weights)
    settings = {
        "seed": seed, "parameters": sum(param.numel() for param in decoder.parameters()),
        "best_epoch": best_epoch, "elapsed_seconds": time.perf_counter() - started, "history": history,
    }
    return decoder.eval(), settings


@torch.no_grad()
def evaluate_decoder(decoders, cached, images, mean_image, scale, levels, args, device, seed):
    conditions = [("mean", "none", 0.0)] + [
        ("clean" if alpha == 0 else "noise_aware", precision, alpha)
        for alpha in levels for precision in PRECISIONS
    ]
    totals = {case: [] for case in conditions}
    previews = {}
    generator = torch.Generator().manual_seed(seed)
    for offset, (batch, target) in enumerate(zip(cached.split(args.batch_size), images.split(args.batch_size))):
        batch = batch.to(device)
        target = target.to(device).float().div_(255)
        noise = normal_like(batch, generator)
        for case in conditions:
            name, precision, alpha = case
            if name == "mean":
                prediction = mean_image.to(device).expand_as(target)
            else:
                prediction = decoders[name](transmit(batch, scale, alpha, precision, noise=noise), alpha)
            totals[case].append(image_metrics(prediction, target).cpu())
            if offset == 0:
                previews[case] = prediction[:4].cpu()
    rows = []
    for (name, precision, alpha), batches in totals.items():
        values = torch.cat(batches)
        if not torch.isfinite(values).all():
            raise RuntimeError("Non-finite reconstruction metrics")
        rows.append({
            "decoder": name, "precision": precision, "alpha": alpha, "sigma": alpha * scale,
            "samples": len(values), **dict(zip(METRICS, values.mean(0).tolist())),
        })
    return rows, previews


def save_examples(path, originals, previews, max_alpha):
    if not HAS_PIL:
        return
    columns = ("Original", "TRAIN mean", "Clean FP16", f"Noisy FP16 (alpha {max_alpha:g})")
    images = (
        originals[:4].float().div_(255), previews["mean", "none", 0.0],
        previews["clean", "fp16", 0.0], previews["noise_aware", "fp16", max_alpha],
    )
    tile, col_width, row_height = 96, 168, 108
    canvas = Image.new("RGB", (len(columns) * col_width, 30 + len(images[0]) * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, group) in enumerate(zip(columns, images)):
        x = col * col_width + (col_width - tile) // 2
        draw.text((col * col_width + col_width // 2, 12), label, fill="black", anchor="mt")
        for row, tensor in enumerate(group):
            pixels = tensor.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST),
                         (x, 30 + row * row_height))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vgg11_bn.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/tmp/vgg_pilot"))
    parser.add_argument("--decoder-dir", type=Path, default=Path("checkpoints/vgg_reconstruction"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-count", type=int, default=4096)
    parser.add_argument("--calibration-count", type=int, default=512)
    parser.add_argument("--validation-count", type=int, default=2048)
    parser.add_argument("--tuning-count", type=int, default=256)
    parser.add_argument("--holdout-count", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--width", type=int, default=24)
    args = parser.parse_args()
    counts = {
        "decoder_train": args.train_count, "calibration": args.calibration_count,
        "utility_validation": args.validation_count, "decoder_tuning": args.tuning_count,
        "reconstruction_holdout": args.holdout_count,
    }
    if min(args.batch_size, args.epochs, args.threads, args.width, *counts.values()) < 1:
        parser.error("All counts, batch size, width, epochs, and threads must be positive")
    if sum(counts.values()) > 50_000:
        parser.error("Partition sizes exceed the CIFAR-10 TRAIN set")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    started = time.perf_counter()
    model = load_model(args.checkpoint, device)
    dataset = get_cifar10(args.data_root, train=True, download=True)
    partitions = make_partitions(len(dataset), counts)
    args.output.mkdir(parents=True, exist_ok=True)
    args.decoder_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output / "partitions.json", {
        "dataset": "CIFAR-10 TRAIN", "seed": SEED, "indices": partitions,
    })
    train, _ = examples(dataset, partitions["decoder_train"])
    calibration, _ = examples(dataset, partitions["calibration"])
    validation, labels = examples(dataset, partitions["utility_validation"])
    tune, _ = examples(dataset, partitions["decoder_tuning"])
    holdout, _ = examples(dataset, partitions["reconstruction_holdout"])
    mean_image = train.float().mean(dim=0, keepdim=True).div_(255)
    scales, clean_correct, pilot = noise_pilot(model, calibration, validation, labels, device, args.batch_size)
    save_csv(args.output / "utility_pilot.csv", pilot)
    worst = {alpha: min(row["correct"] for row in pilot if row["alpha"] == alpha) for alpha in CANDIDATES}
    levels = noise_levels(worst, clean_correct, len(labels))
    metadata = {
        "checkpoint_sha256": checksum(args.checkpoint),
        "seed": SEED, "device": str(device), "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision_version,
        "threads": args.threads, "batch_size": args.batch_size,
        "partition_sizes": counts, "calibration_std": scales,
        "candidate_alphas": list(CANDIDATES), "selected_alphas": levels,
        "worst_validation_correct_per_alpha": worst,
        "full_local_validation_correct": clean_correct,
        "full_local_validation_accuracy": clean_correct / len(labels),
        "accuracy_budget_pp": 2.0, "decoder_width": args.width, "epochs": args.epochs,
        "decoder_learning_rate": 0.001,
        "preview_train_indices": partitions["reconstruction_holdout"][:4],
        "pools": {},
    }
    save_json(args.output / "pilot.json", metadata)
    print(f"Selected noise levels {levels} from {len(labels)} validation images", flush=True)

    all_rows = []
    for index, pool in enumerate(EXPERIMENT_SPLITS):
        print(f"Preparing cached activations for {pool}", flush=True)
        train_cache = activations(model, pool, train, device, args.batch_size)
        tune_cache = activations(model, pool, tune, device, args.batch_size)
        holdout_cache = activations(model, pool, holdout, device, args.batch_size)
        scale = scales[pool]
        seed = SEED + 1000 + 10 * index
        decoders = {}
        settings = {}
        for name, training_levels in (("clean", [0.0]), ("noise_aware", levels[1:])):
            decoders[name], settings[name] = fit_decoder(
                pool, train_cache, train, tune_cache, tune, scale, training_levels, args, device, seed
            )
            destination = args.decoder_dir / f"{pool}_{name}.pt"
            torch.save(decoders[name].cpu().state_dict(), destination)
            decoders[name].to(device)
            print(f"Trained {pool} {name} decoder, best epoch {settings[name]['best_epoch']}", flush=True)
        rows, previews = evaluate_decoder(
            decoders, holdout_cache, holdout, mean_image, scale, levels, args, device, seed + 4
        )
        all_rows.extend({"pool": pool, **row} for row in rows)
        metadata["pools"][pool] = {
            "feature_index": POOL_INDICES[pool], "shape": SAMPLE_SHAPES[pool], "training": settings,
        }
        save_examples(args.output / f"{pool}_examples.png", holdout, previews, levels[-1])
        save_csv(args.output / "reconstruction_metrics.csv", all_rows)
        save_json(args.output / "training_progress.json", metadata)
        print(f"Measured {pool} on {len(holdout)} held-out images", flush=True)

    metadata["elapsed_seconds"] = time.perf_counter() - started
    save_json(args.output / "run.json", metadata)
    print(f"Saved reconstruction pilot results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
