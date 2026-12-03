"""Standalone DeiT-Tiny split-inference and link-aware token-budget experiment."""
import argparse
import csv
import hashlib
import json
import platform
import random
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, Subset
from timm.data import create_transform, resolve_model_data_config

MODEL = "deit_tiny_patch16_224.fb_in1k"
BUDGETS = (196, 147, 98)
PROFILES = {"lan_like": (100, 1), "bandwidth_limited": (5, 20), "high_latency": (100, 80)}
SEED = 606


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merge_tokens(tokens, keep):
    """Single-boundary cosine bipartite averaging. Preserve CLS exactly.

    This is a lightweight ToMe-inspired boundary merger, with standard suffix
    attention. It is distinct from ToMe's layerwise attention-key matching and
    proportional-attention implementation.
    """
    cls, patches = tokens[:, :1], tokens[:, 1:]
    n = patches.shape[1]
    remove = n - keep
    if not 0 <= remove <= n // 2:
        raise ValueError("Keep between half and all patch tokens")
    if remove == 0:
        return tokens
    source, destination = patches[:, ::2], patches[:, 1::2]
    scores = F.normalize(source, dim=-1) @ F.normalize(destination, dim=-1).transpose(1, 2)
    affinity, nearest = scores.max(-1)
    order = affinity.argsort(dim=-1, descending=True, stable=True)
    selected, preserved = order[:, :remove], order[:, remove:]
    expand = lambda indices: indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    target = nearest.gather(1, selected)
    sums = destination.scatter_add(1, expand(target), source.gather(1, expand(selected)))
    counts = destination.new_ones((*destination.shape[:2], 1))
    counts.scatter_add_(1, target.unsqueeze(-1), counts.new_ones((*target.shape, 1)))
    merged = sums / counts
    return torch.cat((cls, source.gather(1, expand(preserved)), merged), dim=1)


class SplitViT(nn.Module):
    def __init__(self, pretrained=True, split=6):
        super().__init__()
        self.backbone = timm.create_model(MODEL, pretrained=pretrained, num_classes=0).eval()
        self.backbone.requires_grad_(False)
        self.split = split
        self.head = nn.Linear(self.backbone.num_features, 10)

    def edge(self, images):
        m = self.backbone
        tokens = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        for block in m.blocks[:self.split]:
            tokens = block(tokens)
        return tokens

    def suffix(self, tokens):
        m = self.backbone
        for block in m.blocks[self.split:]:
            tokens = block(tokens)
        return m.forward_head(m.norm(tokens), pre_logits=True)

    def forward(self, images, keep=196):
        return self.head(self.suffix(merge_tokens(self.edge(images), keep)))


@torch.no_grad()
def features(model, loader, device, budgets=(196,)):
    output = {keep: [] for keep in budgets}
    labels = []
    for images, targets in loader:
        tokens = model.edge(images.to(device))
        for keep in budgets:
            received = merge_tokens(tokens, keep).half().float()
            output[keep].append(model.suffix(received).cpu())
        labels.append(targets)
    return {keep: torch.cat(values) for keep, values in output.items()}, torch.cat(labels)


def standardize(features, mean, std):
    return (features - mean) / std


def make_server(model, device):
    """Serialized localhost inference with one active request at a time."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            n = int(self.headers["X-Tokens"])
            if n not in (197, 148, 99) or length != n * 192 * 2:
                self.send_error(400)
                return
            body = self.rfile.read(length)
            with torch.inference_mode():
                tensor = torch.from_numpy(np.frombuffer(body, dtype="<f2").copy()).reshape(1, n, 192)
                logits = model.head(model.suffix(tensor.to(device).float())).cpu().numpy().astype("<f4").tobytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(logits)))
            self.end_headers()
            self.wfile.write(logits)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@torch.no_grad()
def request(model, image, keep, profile, connection, device):
    start = time.perf_counter()
    tokens = merge_tokens(model.edge(image.to(device)), keep)
    body = tokens.cpu().numpy().astype("<f2").tobytes()
    sync(device)
    edge_ms = (time.perf_counter() - start) * 1000
    rate, rtt = PROFILES[profile]
    time.sleep(rtt / 2000 + len(body) * 8 / (rate * 1e6))
    connection.request("POST", "/infer", body, {"X-Tokens": str(keep + 1)})
    response = connection.getresponse()
    result = response.read()
    if response.status != 200 or len(result) != 40:
        raise RuntimeError(f"Cloud response failed: {response.status}")
    time.sleep(rtt / 2000 + len(result) * 8 / (rate * 1e6))
    return np.frombuffer(result, dtype="<f4").copy(), {
        "end_to_end_ms": (time.perf_counter() - start) * 1000,
        "edge_and_encode_ms": edge_ms, "request_body_bytes": len(body), "response_body_bytes": len(result),
    }


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = SplitViT(split=args.split).to(device).eval()
    transform = create_transform(**resolve_model_data_config(model.backbone), is_training=False)
    CIFAR10.url = "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz"
    train_data = CIFAR10("data", train=True, download=True, transform=transform)
    test_data = CIFAR10("data", train=False, download=True, transform=transform)
    order = torch.randperm(50000, generator=torch.Generator().manual_seed(SEED))
    counts = [args.train_count, 512, 512, args.requests]
    if sum(counts) > 50000 or not 1 <= args.split < 12:
        raise ValueError("Invalid partition sizes or split")
    groups = dict(zip(("train", "head_tuning", "budget_validation", "timing_calibration"), order[:sum(counts)].split(counts)))
    save_json(out / "partitions.json", {
        "train": {key: value.tolist() for key, value in groups.items()},
        "test_accuracy": list(range(args.test_count)),
        "test_timing": list(range(args.test_count, args.test_count + args.requests)),
    })
    def loader(dataset, indices):
        return DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Device {device}. Extracting frozen TRAIN features.", flush=True)
    fit, y = features(model, loader(train_data, groups["train"]), device)
    tuning, yt = features(model, loader(train_data, groups["head_tuning"]), device)
    mean, std = fit[196].mean(0), fit[196].std(0).clamp_min(1e-4)
    x = standardize(fit[196], mean, std).to(device)
    xt = standardize(tuning[196], mean, std).to(device)
    y, yt = y.to(device), yt.to(device)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.003, weight_decay=.01)
    best = -1
    history = []
    rng = torch.Generator().manual_seed(SEED + 1)
    for epoch in range(args.epochs):
        for indices in torch.randperm(len(x), generator=rng).split(256):
            logits = model.head(x[indices])
            loss = F.cross_entropy(logits, y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            correct = int((model.head(xt).argmax(1) == yt).sum())
        history.append({"epoch": epoch + 1, "correct": correct, "samples": len(yt)})
        if correct > best:
            best, best_epoch = correct, epoch + 1
            weights = {key: value.detach().clone() for key, value in model.head.state_dict().items()}
    model.head.load_state_dict(weights)
    # Fold feature standardization into the classifier for all inference paths.
    with torch.no_grad():
        old = model.head.weight.clone()
        model.head.weight.copy_(old / std.to(device))
        model.head.bias.sub_((old * (mean / std).to(device)).sum(1))
    model.eval()
    torch.save(model.head.state_dict(), out / "cifar10_head.pt")
    with torch.no_grad():
        sample = next(iter(loader(test_data, [0])))[0].to(device)
        reference = model.head(model.backbone(sample))
        actual = model.head(model.suffix(model.edge(sample)))
        torch.testing.assert_close(reference, actual, atol=1e-5, rtol=1e-5)
    print(f"Head selected at epoch {best_epoch}; checking token budgets on validation.", flush=True)
    val_features, val_y = features(model, loader(train_data, groups["budget_validation"]), device, BUDGETS)
    with torch.no_grad():
        val_correct = {keep: int((model.head(value.to(device)).argmax(1).cpu() == val_y).sum()) for keep, value in val_features.items()}
    eligible = [keep for keep in BUDGETS if 100 * (val_correct[196] - val_correct[keep]) / len(val_y) <= 2.0]
    print("Validation correct counts:", val_correct, "Eligible:", eligible, flush=True)

    server = make_server(model, device)
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=120)
    timing_rows, policy = [], {}
    try:
        # Exact GPU suffix parity with the actual FP16 HTTP payload for each budget.
        for keep in BUDGETS:
            logits, _ = request(model, sample.cpu(), keep, "lan_like", connection, device)
            with torch.no_grad():
                ref = model.head(model.suffix(merge_tokens(model.edge(sample), keep).half().float())).cpu()
            torch.testing.assert_close(torch.from_numpy(logits).reshape(1,10), ref, atol=1e-4, rtol=1e-4)
        calibration_images = [train_data[int(i)][0].unsqueeze(0) for i in groups["timing_calibration"]]
        test_images = [test_data[i][0].unsqueeze(0) for i in range(args.test_count, args.test_count + args.requests)]
        for phase, images in (("calibration", calibration_images), ("test", test_images)):
            for profile in PROFILES:
                modes = list(BUDGETS) if phase == "calibration" else [*BUDGETS, "adaptive"]
                for mode in modes:
                    keep = policy[profile] if mode == "adaptive" else mode
                    for _ in range(3):
                        request(model, images[0], keep, profile, connection, device)
                # Balanced shuffled ordering reduces order and thermal drift effects.
                order_rng = random.Random(SEED + (phase == "test"))
                for index, image in enumerate(images):
                    ordered = modes.copy()
                    order_rng.shuffle(ordered)
                    for mode in ordered:
                        selected = time.perf_counter()
                        keep = policy[profile] if mode == "adaptive" else mode
                        selector_ms = (time.perf_counter() - selected) * 1000
                        _, row = request(model, image, keep, profile, connection, device)
                        row["end_to_end_ms"] += selector_ms
                        timing_rows.append(dict(phase=phase, profile=profile, mode=str(mode), image=index, keep=keep, selector_ms=selector_ms, **row))
                if phase == "calibration":
                    costs = {keep: np.median([r["end_to_end_ms"] for r in timing_rows if r["phase"] == phase and r["profile"] == profile and r["keep"] == keep]) for keep in eligible}
                    policy[profile] = min(costs, key=costs.get)
                print(phase, profile, "selected", policy[profile], flush=True)
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
    save_csv(out / "requests.csv", timing_rows)
    print("Frozen policy:", policy, "Evaluating TEST accuracy.", flush=True)
    test_features, test_y = features(model, loader(test_data, range(args.test_count)), device, BUDGETS)
    accuracy_rows = []
    with torch.no_grad():
        for keep, value in test_features.items():
            correct = int((model.head(value.to(device)).argmax(1).cpu() == test_y).sum())
            accuracy_rows.append(dict(keep=keep, patch_tokens=196, transmitted_tokens=keep+1, correct=correct, samples=len(test_y), accuracy=correct/len(test_y), request_body_bytes=(keep+1)*192*2))
    save_csv(out / "accuracy.csv", accuracy_rows)
    save_csv(out / "head_tuning.csv", history)
    manifest = {
        "model": MODEL, "split_after_block": args.split, "backbone": "ImageNet-pretrained, frozen",
        "head": "CIFAR-10 linear probe, fitted on TRAIN", "head_epoch": best_epoch,
        "seed": SEED, "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__, "timm": timm.__version__,
        "config": vars(args), "validation_correct": val_correct, "eligible": eligible,
        "policy": policy, "profiles": PROFILES,
        "scope": "Real loopback HTTP, co-located edge/cloud on same device, application-level link delays. Oracle link profile known before request; no probing or model reloading. No reconstruction evaluation.",
        "merging": "One-boundary cosine bipartite averaging of patch hidden states. CLS preserved. Standard suffix attention. No ToMe proportional-attention patch.",
        "accuracy_reference": "Unmerged FP16 transmission with this fitted ViT head; independently measured.",
    }
    # Identify the exact pretrained backbone used for the run.
    digest = hashlib.sha256()
    for name, tensor in model.backbone.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    manifest["backbone_state_sha256"] = digest.hexdigest()
    save_json(out / "run.json", manifest)
    summary = []
    for profile in PROFILES:
        for mode in [*map(str,BUDGETS), "adaptive"]:
            vals = [r["end_to_end_ms"] for r in timing_rows if r["phase"] == "test" and r["profile"] == profile and r["mode"] == mode]
            summary.append(dict(profile=profile, mode=mode, requests=len(vals), p50_ms=float(np.percentile(vals,50)), p95_ms=float(np.percentile(vals,95))))
    save_csv(out / "latency.csv", summary)
    print(json.dumps(accuracy_rows, indent=2))
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="vit_results")
    parser.add_argument("--train-count", type=int, default=4096)
    parser.add_argument("--test-count", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--split", type=int, default=6)
    config = parser.parse_args()
    if min(config.train_count, config.test_count, config.epochs, config.batch_size, config.requests) < 1 or config.test_count + config.requests > 10000:
        parser.error("Positive counts required and TEST accuracy plus timing counts must fit within 10,000")
    run(config)
