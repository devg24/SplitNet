"""Full CIFAR-10 TEST accuracy for every ViT token budget (Tier 0.1).

``--split train`` instead scores the 512 TRAIN budget-validation images, which
the head never trained on; thresholds for the escalation policy are chosen
there, never on TEST.

Runs all 10,000 TEST images through the exact wire path (edge -> merge ->
FP16 -> cloud) for each budget, plus the unsplit FP32 model, which is the
accuracy of both raw upload and full-local inference. Saves per-image logits
and confidences for the offline policy analysis.

    python -m pip install timm            # once, in the project .venv
    python -m splitnet.experiments.vit_accuracy                  # results/vit/accuracy_full/
    python -m splitnet.experiments.vit_accuracy --split train    # results/vit/accuracy_train_validation/

The fitted head comes from the original run (shipped inside the 120-epoch
privacy archive), so no head is retrained here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from splitnet.models.vit import BUDGETS, MODEL, SplitViT, backbone_sha256, load_head, merge_to_budget, payload_bytes, wire_roundtrip

HEAD_ARCHIVE = Path("misc/artifacts/vit_privacy_epochs_120.zip")
HEAD_MEMBER = "vit_privacy_results/original_vit/cifar10_head.pt"
ORIGINAL_RUN_MEMBER = "vit_privacy_results/original_vit/run.json"
ORIGINAL_ACCURACY_MEMBER = "vit_privacy_results/original_vit/accuracy.csv"
PRIVACY_RUN_MEMBER = "vit_privacy_results/run.json"
RAW_RGB_BYTES = 3 * 32 * 32
NATIVE_224_BYTES = 3 * 224 * 224


def wilson(correct: int, n: int, z: float = 1.959963984540054):
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_drop_ci(ref: np.ndarray, other: np.ndarray, z: float = 1.959963984540054):
    """Accuracy drop (ref - other) in points with a paired normal 95% interval."""
    n = len(ref)
    b = int(np.sum(ref & ~other))   # reference right, budget wrong
    c = int(np.sum(~ref & other))   # reference wrong, budget right
    diff = (b - c) / n
    se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n
    return 100 * diff, 100 * (diff - z * se), 100 * (diff + z * se), b, c


def save_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def run(args):
    from timm.data import create_transform, resolve_model_data_config
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR10
    import timm

    torch.manual_seed(0)
    device = pick_device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.head_archive) as archive:
        head_path = out / "cifar10_head.pt"
        head_path.write_bytes(archive.read(HEAD_MEMBER))
        original_run = json.loads(archive.read(ORIGINAL_RUN_MEMBER))
        original_accuracy = list(csv.DictReader(archive.read(ORIGINAL_ACCURACY_MEMBER).decode().splitlines()))
        privacy_run = json.loads(archive.read(PRIVACY_RUN_MEMBER))

    model = SplitViT(pretrained=True, backbone_weights=args.backbone_weights).eval()
    head_sha = load_head(model, head_path)
    backbone_sha = backbone_sha256(model)
    expected_sha = original_run.get("backbone_state_sha256")
    if privacy_run.get("head_sha256") and head_sha != privacy_run["head_sha256"]:
        raise SystemExit("Classifier head file differs from the one the privacy run recorded")
    if expected_sha and backbone_sha != expected_sha and not args.allow_backbone_mismatch:
        raise SystemExit(
            f"Backbone weights differ from the original run ({backbone_sha} != {expected_sha}). "
            "Check the timm version; rerun with --allow-backbone-mismatch only to investigate."
        )
    model.to(device)

    transform = create_transform(**resolve_model_data_config(model.backbone), is_training=False)
    if args.split == "test":
        dataset = CIFAR10(args.data, train=False, download=False, transform=transform)
        indices = list(range(len(dataset)))
    else:
        # TRAIN images the head never saw: the original run's budget-validation group.
        dataset = CIFAR10(args.data, train=True, download=False, transform=transform)
        indices = [int(i) for i in json.loads(Path(args.partitions).read_text())["train"][args.group]]
    if args.max_samples is not None:
        indices = indices[: args.max_samples]
    n = len(indices)
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch_size, shuffle=False, num_workers=0)

    cases = ["full_fp32", *[str(k) for k in BUDGETS]]
    logits = {case: [] for case in cases}
    labels = []
    start = time.perf_counter()
    for images, targets in loader:
        images = images.to(device)
        logits["full_fp32"].append(model.full(images).float().cpu())
        tokens = model.edge(images)
        for keep in BUDGETS:
            received = wire_roundtrip(merge_to_budget(tokens, keep))
            logits[str(keep)].append(model.cloud(received).float().cpu())
        labels.append(targets)
        done = sum(len(t) for t in labels)
        if done % (args.batch_size * 20) == 0 or done == n:
            print(f"{done}/{n} images, {time.perf_counter() - start:.0f}s", flush=True)

    y = torch.cat(labels).numpy()
    stacked = np.stack([torch.cat(logits[case]).numpy() for case in cases])  # (cases, n, 10)
    probs = torch.softmax(torch.from_numpy(stacked), dim=-1).numpy()
    preds = stacked.argmax(-1)
    correct = preds == y[None, :]
    confidence = probs.max(-1)
    np.savez_compressed(
        out / ("test_predictions.npz" if args.split == "test" else "train_validation_predictions.npz"),
        cases=np.array(cases), split=args.split, indices=np.array(indices), labels=y,
        logits=stacked.astype(np.float32), confidence=confidence.astype(np.float32),
        correct=correct,
    )

    ref = correct[cases.index("196")]
    rows = []
    for i, case in enumerate(cases):
        k = int(correct[i].sum())
        low, high = wilson(k, n)
        row = dict(
            case=case,
            transmitted_tokens="" if case == "full_fp32" else int(case) + 1,
            tensor_bytes=RAW_RGB_BYTES if case == "full_fp32" else payload_bytes(int(case)),
            bytes_vs_raw_cifar=round((RAW_RGB_BYTES if case == "full_fp32" else payload_bytes(int(case))) / RAW_RGB_BYTES, 3),
            correct=k, samples=n, accuracy_pct=round(100 * k / n, 3),
            ci95_low_pct=round(100 * low, 3), ci95_high_pct=round(100 * high, 3),
            mean_confidence=round(float(confidence[i].mean()), 4),
        )
        if case in ("full_fp32", "196"):
            row.update(drop_vs_196_pts="", drop_ci95_low="", drop_ci95_high="", ref_right_budget_wrong="", ref_wrong_budget_right="", mcnemar_p="", within_2pt_budget="")
        else:
            d, lo, hi, b, c = paired_drop_ci(ref, correct[i])
            row.update(
                drop_vs_196_pts=round(d, 3), drop_ci95_low=round(lo, 3), drop_ci95_high=round(hi, 3),
                ref_right_budget_wrong=b, ref_wrong_budget_right=c, mcnemar_p=f"{mcnemar_exact(b, c):.3g}",
                within_2pt_budget=("yes" if hi <= 2.0 else "no" if lo > 2.0 else "uncertain"),
            )
        rows.append(row)
    save_csv(out / "accuracy.csv", rows)

    # Reproduction check against the original run's first 1,024 TEST images.
    check = []
    if args.split == "test" and n >= 1024:
        for row in original_accuracy:
            keep = row["keep"]
            now = int(correct[cases.index(keep), :1024].sum())
            check.append(dict(keep=int(keep), original_correct=int(row["correct"]), reproduced_correct=now, difference=now - int(row["correct"])))
        save_csv(out / "reproduction_check_first1024.csv", check)

    manifest = dict(
        model=MODEL, split_after_block=model.split, budgets=list(BUDGETS),
        merge_rule="196/147/98: one bipartite step (original). 49: same step applied twice (196->98->49).",
        wire="FP16 little-endian, CLS + kept patch tokens x 192",
        full_fp32_case="Unsplit FP32 model: accuracy of raw upload and of full-local inference",
        dataset=f"CIFAR-10 {args.split.upper()}" + ("" if args.split == "test" else f" ({args.group} group of {args.partitions})"),
        samples=n, raw_cifar_rgb_bytes=RAW_RGB_BYTES,
        hypothetical_native_224_uint8_bytes=NATIVE_224_BYTES,
        two_point_rule="yes = upper 95% bound of the paired drop <= 2.0; no = lower bound > 2.0; else uncertain",
        device=str(device), machine=platform.machine(), python=platform.python_version(),
        torch=torch.__version__, timm=timm.__version__,
        head_sha256=head_sha, backbone_state_sha256=backbone_sha,
        backbone_matches_original=(expected_sha == backbone_sha) if expected_sha else None,
        runtime_s=round(time.perf_counter() - start, 1),
    )
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
    if check:
        print("Reproduction vs original (first 1,024):", json.dumps(check))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", default=None, help="default: results/vit/accuracy_full (test) or results/vit/accuracy_train_validation (train)")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--partitions", default="results/vit/original_run/partitions.json")
    parser.add_argument("--group", default="budget_validation", help="TRAIN group from the partitions file")
    parser.add_argument("--data", default="data")
    parser.add_argument("--head-archive", default=str(HEAD_ARCHIVE))
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None, help="smoke runs only")
    parser.add_argument("--allow-backbone-mismatch", action="store_true")
    parser.add_argument("--backbone-weights", default=None, help="local DeiT state dict (python -m splitnet.models.vit); default: download via timm")
    args = parser.parse_args()
    if args.output is None:
        args.output = "results/vit/accuracy_full" if args.split == "test" else "results/vit/accuracy_train_validation"
    run(args)


if __name__ == "__main__":
    main()
