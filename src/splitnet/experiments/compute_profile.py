"""Cloud compute time per case on the deployment GPU (T4), batch size 1.

The netem testbed runs the cloud on CPU. This measures what the cloud side of
every case costs on the T4, using real wire payloads produced by the CPU edge
from TEST images, so the testbed's CPU cloud time can be compared with (and,
for the T4-replay policy runs, replaced by) the T4's.

    python -m splitnet.experiments.compute_profile --device cuda      # results/compute/t4_cloud_compute.csv

Timing comes from ``splitnet.networking.cases.cloud_infer``: decode, model, and the copy
of the logits back to the CPU (which synchronizes the GPU), the same span the
netem server reports as X-Compute-Ms.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from splitnet.data import CIFAR10Dataset
from splitnet.networking.cases import VGG_CASES, VIT_CASES, cloud_infer, edge_encode, load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", choices=("vgg", "vit", "both"), default="both")
    parser.add_argument("--images", type=int, default=300, help="timed requests per case")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--start", type=int, default=2000, help="first TEST index (same as the netem static runs)")
    parser.add_argument("--data", default="data")
    parser.add_argument("--vgg-checkpoint", default="checkpoints/vgg11_bn.pt")
    parser.add_argument("--vit-head", default="results/vit/accuracy_full/cifar10_head.pt")
    parser.add_argument("--output", default="results/compute/t4_cloud_compute.csv")
    parser.add_argument("--backbone-weights", default=None, help="local DeiT state dict; default: download via timm")
    parser.add_argument("--head-archive", default="misc/artifacts/vit_privacy_epochs_120.zip")
    parser.add_argument("--original-run", default="results/vit/original_run/run.json", help="holds the expected backbone fingerprint")
    args = parser.parse_args()

    torch.set_num_threads(2)
    head = Path(args.vit_head)
    if args.models in ("vit", "both") and not head.exists():
        # The head is not in Git; take it from the committed privacy archive, as vit_accuracy does.
        with zipfile.ZipFile(args.head_archive) as archive:
            head.parent.mkdir(parents=True, exist_ok=True)
            head.write_bytes(archive.read("vit_privacy_results/original_vit/cifar10_head.pt"))
    cloud = load_models(args.models, args.vgg_checkpoint, args.vit_head, device=args.device, backbone_weights=args.backbone_weights)
    if cloud.vit is not None and args.backbone_weights:
        from splitnet.models.vit import backbone_sha256

        expected = json.loads(Path(args.original_run).read_text()).get("backbone_state_sha256")
        if expected and backbone_sha256(cloud.vit) != expected:
            raise SystemExit("DeiT weights differ from the original run's backbone; re-export with python -m splitnet.models.vit")
    edge = load_models(args.models, args.vgg_checkpoint, args.vit_head, device="cpu", backbone_weights=args.backbone_weights)
    test = CIFAR10Dataset(args.data, train=False, download=False)
    cases = [("vgg", c) for c in VGG_CASES if c != "local" and args.models in ("vgg", "both")]
    cases += [("vit", c) for c in VIT_CASES if c != "local" and args.models in ("vit", "both")]

    rows = []
    for model, case in cases:
        bodies = [edge_encode(edge, model, case, test.data[args.start + i]) for i in range(args.images)]
        for body in bodies[: args.warmup]:
            cloud_infer(cloud, model, case, body)
        times = np.array([cloud_infer(cloud, model, case, body)[1] for body in bodies])
        row = dict(model=model, case=case, requests=len(times), request_bytes=len(bodies[0]),
                   p50_ms=round(float(np.percentile(times, 50)), 3), p95_ms=round(float(np.percentile(times, 95)), 3),
                   mean_ms=round(float(times.mean()), 3), min_ms=round(float(times.min()), 3))
        rows.append(row)
        print(row, flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from splitnet.models.vit import backbone_sha256

    meta = dict(device=args.device,
                vit_implementation=getattr(cloud.vit, "implementation", None) if cloud.vit is not None else None,
                vit_preprocess="timm/PIL" if cloud.vit_transform is not None else "plain PyTorch (deit_lite.preprocess_uint8)",
                backbone_state_sha256=backbone_sha256(cloud.vit) if cloud.vit is not None else None,
                device_name=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.machine(),
                torch=torch.__version__, python=platform.python_version(), images=args.images, warmup=args.warmup,
                start_index=args.start, batch_size=1,
                span="decode + model + logits copy to CPU (cloud_infer), same as the netem server's X-Compute-Ms")
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
