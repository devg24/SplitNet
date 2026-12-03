"""Verify and benchmark the clean HTTP pipeline against the local model."""
import argparse
import csv
from dataclasses import asdict
from http.client import HTTPConnection
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms

from splitnet.networking.http_client import EdgeClient, PROFILES
from splitnet.models.vgg import EXPERIMENT_SPLITS, load_model
from splitnet.networking.transport import MAX_BATCH, elapsed_ms, preprocess, sync
from splitnet.experiments.vgg_baseline import checksum

HTTP_CASES = [("raw", "uint8")] + [
    (pool, dtype) for pool in EXPERIMENT_SPLITS for dtype in ("fp32", "fp16")
]
METRICS = (
    "request_tensor_bytes", "request_body_bytes", "response_body_bytes",
    "edge_compute_ms", "request_encode_ms", "cloud_decode_ms", "cloud_compute_ms",
    "cloud_encode_ms", "response_decode_ms", "http_ms", "scheduled_link_delay_ms",
    "end_to_end_ms",
)


def case_name(mode: str, precision: str) -> str:
    return f"{mode}_{precision}"


@torch.inference_mode()
def verify(client: EdgeClient, images: torch.Tensor, labels: torch.Tensor, batch_size: int) -> dict:
    """Compare every sample with the precision-matched local reference."""
    correct = 0
    results = {
        case_name(*case): {
            "correct": 0, "reference_prediction_disagreements": 0,
            "full_local_prediction_disagreements": 0, "max_abs_logit_delta": 0.0,
        }
        for case in HTTP_CASES
    }
    for batch, targets in zip(images.split(batch_size), labels.split(batch_size)):
        inputs = preprocess(batch.to(client.device))
        full = client.model(inputs).cpu()
        correct += int((full.argmax(dim=1) == targets).sum())
        for mode, precision in HTTP_CASES:
            reference = full
            if mode != "raw":
                activation = client.model.edge(inputs, mode)
                if precision == "fp16":
                    activation = activation.half().float()
                reference = client.model.cloud(activation, mode).cpu()
            logits, _ = client.infer(batch, mode, precision, PROFILES["unshaped"])
            name = case_name(mode, precision)
            torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-5, msg=lambda m: f"{name}: {m}")
            predictions = logits.argmax(dim=1)
            entry = results[name]
            entry["reference_prediction_disagreements"] += int((predictions != reference.argmax(dim=1)).sum())
            entry["full_local_prediction_disagreements"] += int((predictions != full.argmax(dim=1)).sum())
            entry["correct"] += int((predictions == targets).sum())
            entry["max_abs_logit_delta"] = max(
                entry["max_abs_logit_delta"], (logits - reference).abs().max().item()
            )

    if any(row["reference_prediction_disagreements"] for row in results.values()):
        raise AssertionError("HTTP inference changed predictions relative to the local precision-matched reference")
    results["full_local"] = {"correct": correct}
    for row in results.values():
        row["accuracy"] = row["correct"] / len(labels)
    return results


def summarize(rows: list[dict]) -> dict:
    summary = {"requests": len(rows)}
    for metric in METRICS:
        if metric in rows[0]:
            values = [row[metric] for row in rows]
            if metric.endswith("_bytes"):
                summary[metric] = values[0]
            else:
                p50, p95 = np.percentile(values, [50, 95])
                summary[metric] = {"p50": float(p50), "p95": float(p95)}
    return summary


@torch.inference_mode()
def benchmark(client: EdgeClient, images: torch.Tensor, profiles: list[str], repeats: int, warmup: int):
    measurements = []
    summaries = {}
    # Separate single-image latency measurement from batched accuracy validation.
    for profile_name in profiles:
        profile = PROFILES[profile_name]
        cases = HTTP_CASES + [("local", "fp32")] if profile_name == profiles[0] else HTTP_CASES
        for mode, precision in cases:
            name = "full_local" if mode == "local" else case_name(mode, precision)
            row_profile = "local" if mode == "local" else profile_name
            rows = []
            for index in range(-warmup, repeats):
                sample_index = (index + warmup if index < 0 else index) % len(images)
                image = images[sample_index:sample_index + 1]
                if mode == "local":
                    started = time.perf_counter()
                    client.model(preprocess(image.to(client.device))).cpu()
                    sync(client.device)
                    duration = elapsed_ms(started)
                    metrics = {
                        "request_tensor_bytes": 0, "request_body_bytes": 0, "response_body_bytes": 0,
                        "edge_compute_ms": duration, "end_to_end_ms": duration,
                    }
                else:
                    _, metrics = client.infer(image, mode, precision, profile)
                if index >= 0:
                    rows.append({
                        "profile": row_profile, "case": name, "request": index,
                        "test_index": sample_index, **metrics,
                    })
            measurements.extend(rows)
            summary = summarize(rows)
            summaries.setdefault(row_profile, {})[name] = summary
            print(
                f"{row_profile:20} {name:14} "
                f"p50={summary['end_to_end_ms']['p50']:8.2f} ms "
                f"p95={summary['end_to_end_ms']['p95']:8.2f} ms",
                flush=True,
            )
    return summaries, measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vgg11_bn.pt"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=257)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile", action="append", choices=PROFILES, help="Repeat to select profiles")
    parser.add_argument("--output", type=Path, default=Path("results/tmp/http_baseline.json"))
    args = parser.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH}")
    if not 1 <= args.samples <= 10_000 or min(args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("Use 1–10000 samples, positive repeats and threads, and nonnegative warm-up")

    profiles = list(dict.fromkeys(args.profile or PROFILES))
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    digest = checksum(args.checkpoint)

    connection = HTTPConnection(args.host, args.port, timeout=60)
    try:
        client = EdgeClient(model, device, connection)
        server = client.health()
        if server["checkpoint_sha256"] != digest:
            raise RuntimeError("Edge and cloud checkpoint hashes differ")

        dataset = datasets.CIFAR10(
            args.data_root, train=False, transform=transforms.PILToTensor(), download=True
        )
        examples = [dataset[i] for i in range(args.samples)]
        images = torch.stack([image for image, _ in examples])
        labels = torch.tensor([label for _, label in examples])
        accuracy = verify(client, images, labels, args.batch_size)
        print(
            f"Verified {args.samples} test images across all HTTP cases. "
            f"Final batch size: {(args.samples - 1) % args.batch_size + 1}.",
            flush=True,
        )
        summaries, measurements = benchmark(client, images, profiles, args.repeats, args.warmup)
    finally:
        connection.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    request_log = args.output.with_suffix(".requests.csv")
    with request_log.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("profile", "case", "request", "test_index", *METRICS),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(measurements)
    report = {
        "checkpoint_sha256": digest,
        "edge": {
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "device": str(device), "torch_threads": args.threads,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        },
        "cloud": server,
        "server_address": f"{args.host}:{args.port}",
        "verification": {
            "dataset": "CIFAR-10 test", "test_index_range": [0, args.samples - 1],
            "samples": args.samples, "batch_size": args.batch_size,
            "last_batch_size": (args.samples - 1) % args.batch_size + 1,
            "logit_rtol": 1e-5, "logit_atol": 1e-5, "cases": accuracy,
        },
        "benchmark": {
            "batch_size": 1, "requests_per_case": args.repeats, "warmup_per_case": args.warmup,
            "concurrency": 1, "request_log": request_log.name,
            "profiles": [asdict(PROFILES[profile]) for profile in profiles],
            "emulation": "Application delay per direction = configured RTT/2 + HTTP body bits/link rate.",
            "bytes_scope": "HTTP bodies only. Headers, transport framing, and retransmissions excluded.",
            "cases": summaries,
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} and {request_log}")


if __name__ == "__main__":
    main()
