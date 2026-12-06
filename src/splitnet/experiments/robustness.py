"""Robustness experiments: attacker strength, controls, noise frontier, re-identification and latency crossover.

Subcommands write to results/vgg/, results/vit/, results/networking/ and results/comparison/:

  control   class-conditional TRAIN mean control vs the global mean (VGG, 512 TEST)
  attack    retrain VGG decoders for up to 120 epochs; score best-by-8/20/60/120 on 512 TEST
  noise     wider alpha sweep and extra noise seeds on 10,000 TEST; noise-aware
            decoders at the new alphas for Pools 1-3
  vit49     49-token ViT decoder (same recipe as the 120-epoch run) plus a Mac
            reproduction check of the saved 98-token decoder
  reid      rank-1 re-identification of reconstructions among the 512 TEST originals
  crossover edge-slowdown crossover from saved netem stage times

Accuracy and reconstruction metrics do not depend on the hardware beyond float rounding;
only latency does, and no latency is measured here.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn

from splitnet.data import get_cifar10
from splitnet.models.vgg import EXPERIMENT_SPLITS, load_model
from splitnet.attacks.reconstruction import ReconstructionDecoder, image_metrics, transmit
from splitnet.networking.transport import SAMPLE_SHAPES, preprocess

METRICS = ("mse", "psnr_db", "ssim")
PRECISIONS = ("fp32", "fp16")


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def pilot_partitions():
    return json.loads(Path("results/vgg/pilot/partitions.json").read_text())["indices"]


def pilot_config():
    config = json.loads(Path("results/vgg/pilot/run.json").read_text())
    return config["calibration_std"], config["selected_alphas"], config["decoder_width"]


def images_labels(dataset, indices):
    images = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([dataset.targets[i] for i in indices])
    return images, labels


def test_set(count=None):
    test = get_cifar10("data", train=False, download=True)
    images = torch.from_numpy(test.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(test.targets)
    return (images, labels) if count is None else (images[:count], labels[:count])


def scores(prediction, target):
    return image_metrics(prediction, target)


# ---------------------------------------------------------------- control
@torch.inference_mode()
def run_control(args):
    out = Path("results/vgg/controls")
    train = get_cifar10("data", train=True, download=True)
    parts = pilot_partitions()
    fit_images, fit_labels = images_labels(train, parts["decoder_train"])
    fit = fit_images.float().div(255)
    global_mean = fit.mean(0, keepdim=True)
    class_means = torch.stack([fit[fit_labels == c].mean(0) for c in range(10)])
    test_images, test_labels = test_set(512)
    target = test_images.float().div(255)

    model = load_model("checkpoints/vgg11_bn.pt", torch.device("cpu"))
    predicted = torch.cat([model(preprocess(b)).argmax(1) for b in test_images.split(128)])

    rows = []
    for name, prediction in (
        ("global_train_mean", global_mean.expand_as(target)),
        ("class_mean_vgg_predicted", class_means[predicted]),
        ("class_mean_true_label", class_means[test_labels]),
    ):
        values = scores(prediction, target)
        rows.append({"control": name, "samples": len(target), **dict(zip(METRICS, values.mean(0).tolist()))})
    save_csv(out / "controls.csv", rows)
    save_json(out / "run.json", {
        "test_indices": "0-511", "fit_partition": "pilot decoder_train (4,096 TRAIN)",
        "vgg_predicted_accuracy_on_512": float((predicted == test_labels).float().mean()),
        "torch": torch.__version__,
    })
    for row in rows:
        print(row)


# ---------------------------------------------------------------- attacker duration
def cache(model, pool, images, batch_size=256):
    with torch.no_grad():
        return torch.cat([model.edge(preprocess(b), pool) for b in images.split(batch_size)])


def normal_like(activation, generator):
    return torch.randn(activation.shape, generator=generator).to(activation.device)


@torch.no_grad()
def tuning_mse(decoder, cached, images, scale, levels, seed, batch_size=64):
    decoder.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for batch, target in zip(cached.split(batch_size), images.split(batch_size)):
        target = target.float().div(255)
        noise = normal_like(batch, generator) if any(levels) else None
        for alpha in levels:
            for precision in PRECISIONS:
                prediction = decoder(transmit(batch, scale, alpha, precision, noise=noise), alpha)
                total += nn.functional.mse_loss(prediction, target).item() * len(batch)
    return total / (len(images) * len(levels) * len(PRECISIONS))


def fit_with_snapshots(pool, train, train_images, tune, tune_images, scale, levels, width, epochs,
                       checkpoints, seed, batch_size=64):
    """reconstruction pilot recipe (Adam 1e-3, batch 64, MSE, best tuning epoch), extended to more epochs.

    Returns the best weights seen within the first k epochs for every k in checkpoints.
    """
    torch.manual_seed(seed)
    decoder = ReconstructionDecoder(SAMPLE_SHAPES[pool], width).to(train.device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.001)
    order_rng = torch.Generator().manual_seed(seed + 1)
    noise_rng = torch.Generator().manual_seed(seed + 2)
    schedule = [(alpha, precision) for alpha in levels for precision in PRECISIONS]
    best, best_epoch, best_weights = float("inf"), 0, None
    snapshots, history, step = {}, [], 0
    for epoch in range(1, epochs + 1):
        decoder.train()
        for indices in torch.randperm(len(train), generator=order_rng).split(batch_size):
            alpha, precision = schedule[step % len(schedule)]
            indices = indices.to(train.device)
            batch = train[indices]
            targets = train_images[indices].float().div(255)
            noise = normal_like(batch, noise_rng) if alpha else None
            loss = nn.functional.mse_loss(decoder(transmit(batch, scale, alpha, precision, noise=noise), alpha), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        loss = tuning_mse(decoder, tune, tune_images, scale, levels, seed + 3)
        history.append({"epoch": epoch, "tuning_mse": loss})
        if loss < best:
            best, best_epoch = loss, epoch
            best_weights = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
        if epoch in checkpoints:
            snapshots[epoch] = (best_epoch, best_weights)
        if epoch % 10 == 0:
            print(f"  {pool} levels {levels} epoch {epoch}: tuning MSE {loss:.5f} (best epoch {best_epoch})", flush=True)
    return snapshots, history


@torch.no_grad()
def score_decoder(state, pool, width, cached, images, scale, alpha, precision, seed, batch_size=128,
                  keep=False):
    decoder = ReconstructionDecoder(SAMPLE_SHAPES[pool], width)
    decoder.load_state_dict(state)
    decoder.to(cached.device).eval()
    generator = torch.Generator().manual_seed(seed)
    values, outputs = [], []
    for batch, target in zip(cached.split(batch_size), images.split(batch_size)):
        target = target.float().div(255)
        noise = normal_like(batch, generator)
        prediction = decoder(transmit(batch, scale, alpha, precision, noise=noise), alpha)
        values.append(scores(prediction, target))
        if keep:
            outputs.append(prediction)
    values = torch.cat(values)
    return values, (torch.cat(outputs) if keep else None)


def run_attack(args):
    torch.set_num_threads(args.threads)
    out = Path("results/vgg/attacker_duration")
    out = out / args.device if args.device != "cpu" else out
    scales, levels, width = pilot_config()
    parts = pilot_partitions()
    train = get_cifar10("data", train=True, download=True)
    train_images, _ = images_labels(train, parts["decoder_train"])
    tune_images, _ = images_labels(train, parts["decoder_tuning"])
    test_images, _ = test_set(512)
    device = torch.device(args.device)
    train_images, tune_images, test_images = (x.to(device) for x in (train_images, tune_images, test_images))
    model = load_model("checkpoints/vgg11_bn.pt", device)

    out.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(set(args.checkpoints))
    tag = "-".join(args.pools)
    rows, meta = [], {"epochs": args.epochs, "checkpoints": checkpoints, "pools": {}, "torch": torch.__version__,
                      "device": args.device, "threads": args.threads}
    reconstructions = {}
    for pool in args.pools:
        index = EXPERIMENT_SPLITS.index(pool)
        seed = 303 + 1000 + 10 * index  # reconstruction pilot seeds
        eval_seed = 404 + 1000 + 10 * index  # TEST evaluation seeds
        caches = [cache(model, pool, x) for x in (train_images, tune_images, test_images)]
        meta["pools"][pool] = {}
        for name, training_levels in (("clean", [0.0]), ("noise_aware", levels[1:])):
            started = time.perf_counter()
            snapshots, history = fit_with_snapshots(
                pool, caches[0], train_images, caches[1], tune_images, scales[pool], training_levels, width,
                args.epochs, checkpoints, seed,
            )
            meta["pools"][pool][name] = {"elapsed_seconds": time.perf_counter() - started,
                                         "history": history,
                                         "selected": {k: v[0] for k, v in snapshots.items()}}
            eval_alpha = 0.0 if name == "clean" else levels[-1]
            for budget, (best_epoch, state) in snapshots.items():
                values, recon = score_decoder(state, pool, width, caches[2], test_images, scales[pool],
                                              eval_alpha, "fp16", eval_seed, keep=(budget == max(checkpoints)))
                rows.append({"pool": pool, "decoder": name, "alpha": eval_alpha, "precision": "fp16",
                             "max_epochs": budget, "selected_epoch": best_epoch, "samples": len(values),
                             **dict(zip(METRICS, values.cpu().mean(0).tolist()))})
                if recon is not None:
                    reconstructions[f"{pool}_{name}"] = recon.half().cpu()
                    torch.save(state, out / f"{pool}_{name}_{budget}.pt")
            print(f"{pool} {name}: " + ", ".join(
                f"{r['max_epochs']}ep->{r['ssim']:.4f} (ep {r['selected_epoch']})"
                for r in rows if r["pool"] == pool and r["decoder"] == name), flush=True)
            save_csv(out / f"metrics_{tag}.csv", rows)
            save_json(out / f"run_{tag}.json", meta)
    torch.save(reconstructions, out / f"test_reconstructions_{tag}.pt")


# ---------------------------------------------------------------- noise frontier
@torch.inference_mode()
def run_noise(args):
    torch.set_num_threads(args.threads)
    out = Path("results/vgg/noise_sweep")
    device = torch.device(args.device)
    scales, _, width = pilot_config()
    model = load_model("checkpoints/vgg11_bn.pt", device)
    images, labels = test_set()
    clean = sum(int((model(preprocess(b.to(device))).argmax(1).cpu() == y).sum())
                for b, y in zip(images.split(500), labels.split(500)))
    rows = []
    for seed in args.seeds:
        for index, pool in enumerate(EXPERIMENT_SPLITS):
            counts = {a: 0 for a in args.alphas}
            generator = torch.Generator().manual_seed(seed + 100 + index)
            for batch, target in zip(images.split(500), labels.split(500)):
                activation = model.edge(preprocess(batch.to(device)), pool)
                noise = normal_like(activation, generator)
                for alpha in args.alphas:
                    received = transmit(activation, scales[pool], alpha, "fp16", noise=noise)
                    counts[alpha] += int((model.cloud(received, pool).argmax(1).cpu() == target).sum())
            for alpha, correct in counts.items():
                rows.append({"seed": seed, "pool": pool, "precision": "fp16", "alpha": alpha,
                             "correct": correct, "accuracy_pct": correct / 100,
                             "drop_pp": (clean - correct) / 100})
            print(f"seed {seed} {pool}: " + ", ".join(f"a{a}:{c/100:.2f}" for a, c in counts.items()), flush=True)
            save_csv(out / f"accuracy{args.tag}.csv", rows)
    save_json(out / f"accuracy_run{args.tag}.json", {"clean_correct": clean, "seeds": args.seeds, "alphas": args.alphas,
                                          "device": str(device), "torch": torch.__version__})


def run_noise_recon(args):
    """Noise-aware decoder trained at one larger alpha, scored on the 512 TEST images.

    Alphas here were read off the TEST accuracy sweep (largest level meeting the 2-point budget on every
    seed), so this traces a descriptive frontier, not a validated setting.
    """
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    out = Path("results/vgg/noise_sweep")
    scales, _, width = pilot_config()
    parts = pilot_partitions()
    train = get_cifar10("data", train=True, download=True)
    train_images, _ = images_labels(train, parts["decoder_train"])
    tune_images, _ = images_labels(train, parts["decoder_tuning"])
    test_images, _ = test_set(512)
    model = load_model("checkpoints/vgg11_bn.pt", device)
    rows = []
    for pair in args.settings:
        pool, alpha = pair.split(":")
        alpha = float(alpha)
        index = EXPERIMENT_SPLITS.index(pool)
        images = [x.to(device) for x in (train_images, tune_images, test_images)]
        caches = [cache(model, pool, x) for x in images]
        snapshots, _ = fit_with_snapshots(pool, caches[0], images[0], caches[1], images[1], scales[pool],
                                          [alpha], width, args.epochs, args.checkpoints, 303 + 1000 + 10 * index)
        for budget, (best_epoch, state) in sorted(snapshots.items()):
            values, _ = score_decoder(state, pool, width, caches[2], images[2], scales[pool], alpha, "fp16",
                                      404 + 1000 + 10 * index)
            rows.append({"pool": pool, "alpha": alpha, "max_epochs": budget, "selected_epoch": best_epoch,
                         "samples": len(values), **dict(zip(METRICS, values.cpu().mean(0).tolist()))})
            print(rows[-1], flush=True)
        save_csv(out / "reconstruction.csv", rows)


# ---------------------------------------------------------------- edge crossover
def run_crossover(args):
    """How much slower must the edge be before offloading beats fully local inference?

    Model: each case's request time = k * (measured edge p50) + (measured non-edge p50), where k is
    the edge slowdown relative to the testbed container CPU. Non-edge time uses the static T4 estimate
    (or CPU cloud). Local inference is all edge time. Uses saved netem static requests only.
    """
    import statistics
    out = Path("results/networking/edge_crossover")
    t4 = {}
    with open("results/networking/static/t4_estimate/summary.csv") as stream:
        for row in csv.DictReader(stream):
            t4[row["profile"], row["model"], row["case"]] = row
    rows = []
    for profile_dir in sorted(Path("results/networking/static/cpu").iterdir()):
        requests = {}
        with open(profile_dir / "requests.csv") as stream:
            for row in csv.DictReader(stream):
                requests.setdefault((row["model"], row["case"]), []).append(row)
        for model in ("vgg", "vit"):
            local = statistics.median(float(r["total_ms"]) for r in requests[model, "local"])
            for (m, case), items in requests.items():
                if m != model or case == "local":
                    continue
                edge = statistics.median(float(r["edge_ms"]) for r in items)
                total_cpu = statistics.median(float(r["total_ms"]) for r in items)
                key = (profile_dir.name, model, case)
                total_t4 = float(t4[key]["t4_cloud_p50_ms"]) if key in t4 else None
                for cloud, total in (("cpu", total_cpu), ("t4", total_t4)):
                    if total is None:
                        continue
                    rest = total - edge
                    # k * local > k * edge + rest  =>  k > rest / (local - edge)
                    k = rest / (local - edge) if local > edge else float("inf")
                    rows.append({"profile": profile_dir.name, "model": model, "case": case, "cloud": cloud,
                                 "edge_p50_ms": round(edge, 3), "non_edge_p50_ms": round(rest, 3),
                                 "local_p50_ms": round(local, 3), "breakeven_edge_slowdown": round(k, 2)})
    save_csv(out / "crossover.csv", rows)
    for row in rows:
        if row["profile"] == "bandwidth_limited" and row["case"] in ("raw", "pool5-fp16", "49", "98", "196"):
            print(row)


# ---------------------------------------------------------------- re-identification
def rank1(reconstructions, originals, chunk=128):
    """Fraction of reconstructions whose nearest original (pixel MSE) is their own image; also top-5."""
    recon = reconstructions.float().flatten(1)
    orig = originals.float().flatten(1)
    hits1 = hits5 = 0
    for start in range(0, len(recon), chunk):
        block = recon[start:start + chunk]
        distances = torch.cdist(block, orig)
        own = torch.arange(start, start + len(block))
        ranks = (distances < distances[torch.arange(len(block)), own].unsqueeze(1)).sum(1)
        hits1 += int((ranks == 0).sum())
        hits5 += int((ranks < 5).sum())
    return hits1 / len(recon), hits5 / len(recon)


def run_reid(args):
    out = Path("results/comparison/reidentification")
    rows = []
    test_images, _ = test_set(512)
    originals = test_images.float().div(255)
    for path in sorted((Path("results/vgg/attacker_duration")).glob("test_reconstructions*.pt")):
        for name, recon in torch.load(path).items():
            top1, top5 = rank1(recon, originals)
            rows.append({"model": "vgg", "setting": name, "candidates": len(originals),
                         "rank1_pct": 100 * top1, "top5_pct": 100 * top5})
    vit = Path("results/vit/reconstruction/tokens_49") / "test_reconstructions.pt"
    if vit.exists():
        saved = torch.load(vit)
        vit_originals = saved["originals"].float()
        for keep, recon in sorted(saved["reconstructions"].items()):
            top1, top5 = rank1(recon, vit_originals)
            rows.append({"model": "vit", "setting": f"{keep}_tokens", "candidates": len(vit_originals),
                         "rank1_pct": 100 * top1, "top5_pct": 100 * top5})
    rows.append({"model": "chance", "setting": "uniform guess", "candidates": 512,
                 "rank1_pct": 100 / 512, "top5_pct": 500 / 512})
    save_csv(out / "reid.csv", rows)
    for row in rows:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("control")
    attack = sub.add_parser("attack")
    attack.add_argument("--pools", nargs="+", default=list(EXPERIMENT_SPLITS))
    attack.add_argument("--epochs", type=int, default=120)
    attack.add_argument("--checkpoints", type=int, nargs="+", default=[8, 20, 60, 120])
    attack.add_argument("--threads", type=int, default=8)
    attack.add_argument("--device", default="cpu")
    noise = sub.add_parser("noise")
    noise.add_argument("--seeds", type=int, nargs="+", default=[404, 405, 406])
    noise.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0])
    noise.add_argument("--threads", type=int, default=2)
    noise.add_argument("--device", default="mps")
    noise.add_argument("--tag", default="")
    recon = sub.add_parser("noise-recon")
    recon.add_argument("--settings", nargs="+", default=["pool2:0.7", "pool3:0.8", "pool4:2.0"])
    recon.add_argument("--epochs", type=int, default=60)
    recon.add_argument("--checkpoints", type=int, nargs="+", default=[8, 60])
    recon.add_argument("--threads", type=int, default=2)
    recon.add_argument("--device", default="mps")
    sub.add_parser("crossover")
    sub.add_parser("reid")
    args = parser.parse_args()
    {"reid": run_reid, "crossover": run_crossover, "control": run_control, "attack": run_attack, "noise": run_noise,
     "noise-recon": run_noise_recon}[args.command](args)


if __name__ == "__main__":
    main()
