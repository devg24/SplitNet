"""Generate publication-ready figures from full TEST evaluation results.

Usage:
    python -m splitnet.analysis.figures --results-dir results/vgg/main --output results/vgg/main/figures
    python -m splitnet.analysis.figures --results-dir results/tmp/vgg_sweep_smoke --output results/tmp/vgg_sweep_smoke/figures
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:
    raise ImportError(
        "matplotlib is required for figure generation.\n"
        "Install with: pip install -e '.[figures]'"
    ) from None

# Payload bytes per image, derived from the VGG11-BN architecture.
# These are tensor bytes only (no framing/headers).
PAYLOAD_BYTES = {
    ("raw", "uint8"): 3 * 32 * 32,          # 3,072
    ("pool1", "fp32"): 64 * 16 * 16 * 4,    # 65,536
    ("pool1", "fp16"): 64 * 16 * 16 * 2,    # 32,768
    ("pool2", "fp32"): 128 * 8 * 8 * 4,     # 32,768
    ("pool2", "fp16"): 128 * 8 * 8 * 2,     # 16,384
    ("pool3", "fp32"): 256 * 4 * 4 * 4,     # 16,384
    ("pool3", "fp16"): 256 * 4 * 4 * 2,     # 8,192
    ("pool4", "fp32"): 512 * 2 * 2 * 4,     # 8,192
    ("pool4", "fp16"): 512 * 2 * 2 * 2,     # 4,096
    ("pool5", "fp32"): 512 * 1 * 1 * 4,     # 2,048
    ("pool5", "fp16"): 512 * 1 * 1 * 2,     # 1,024
}

POOLS = ("pool1", "pool2", "pool3", "pool4", "pool5")

POOL_COLORS = {
    "pool1": "#1f77b4",
    "pool2": "#ff7f0e",
    "pool3": "#2ca02c",
    "pool4": "#d62728",
    "pool5": "#9467bd",
}

POOL_LABELS = {
    "pool1": "Pool 1 (64\u00d716\u00d716)",
    "pool2": "Pool 2 (128\u00d78\u00d78)",
    "pool3": "Pool 3 (256\u00d74\u00d74)",
    "pool4": "Pool 4 (512\u00d72\u00d72)",
    "pool5": "Pool 5 (512\u00d71\u00d71)",
}


def read_csv(path):
    """Read a CSV file and return a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_accuracy_vs_noise(accuracy_rows, clean_accuracy, output_path):
    """Line plot: accuracy vs noise level, one line per pool.

    Solid lines for FP32, dashed for FP16. Horizontal reference lines
    at the clean baseline and the 2pp budget floor.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for pool in POOLS:
        for precision, ls, marker in [("fp32", "-", "o"), ("fp16", "--", "s")]:
            subset = sorted(
                [r for r in accuracy_rows
                 if r["pool"] == pool and r["precision"] == precision],
                key=lambda r: float(r["alpha"]),
            )
            alphas = [float(r["alpha"]) for r in subset]
            accs = [float(r["accuracy"]) * 100 for r in subset]
            ax.plot(
                alphas, accs, color=POOL_COLORS[pool], linestyle=ls,
                marker=marker, markersize=5, linewidth=1.5,
            )

    # Reference lines
    ax.axhline(
        y=clean_accuracy * 100, color="gray", linestyle=":", linewidth=1.5,
    )
    floor = (clean_accuracy - 0.02) * 100
    ax.axhline(y=floor, color="red", linestyle=":", linewidth=1, alpha=0.6)

    # Custom legend
    pool_handles = [
        Line2D([0], [0], color=POOL_COLORS[p], linewidth=1.5, label=POOL_LABELS[p])
        for p in POOLS
    ]
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", label="FP32"),
        Line2D([0], [0], color="black", linestyle="--", label="FP16"),
        Line2D([0], [0], color="gray", linestyle=":", label=f"Clean ({clean_accuracy*100:.2f}%)"),
        Line2D([0], [0], color="red", linestyle=":", alpha=0.6, label=f"2pp floor ({floor:.2f}%)"),
    ]
    ax.legend(handles=pool_handles + style_handles, fontsize=8, loc="lower left", ncol=2)

    ax.set_xlabel("Relative noise level (\u03b1)", fontsize=11)
    ax.set_ylabel("Top-1 accuracy (%)", fontsize=11)
    ax.set_title("Classification Accuracy Under Gaussian Noise (CIFAR-10 TEST)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=max(0, floor - 1))

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_reconstruction_vs_noise(recon_rows, output_path):
    """Dual-panel plot: SSIM (left) and PSNR (right) vs noise level.

    Shows noise-aware decoder results at FP16, with the mean-image
    control as a horizontal reference.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Mean-image baseline (same across pools)
    mean_rows = [r for r in recon_rows if r["decoder"] == "mean"]
    mean_ssim = float(mean_rows[0]["ssim"]) if mean_rows else None
    mean_psnr = float(mean_rows[0]["psnr_db"]) if mean_rows else None

    for pool in POOLS:
        # Use FP16 results: clean at alpha=0, noise_aware at alpha>0
        subset = sorted(
            [r for r in recon_rows
             if r["pool"] == pool and r["precision"] == "fp16"
             and r["decoder"] in ("clean", "noise_aware")],
            key=lambda r: float(r["alpha"]),
        )
        if not subset:
            continue

        alphas = [float(r["alpha"]) for r in subset]
        ssims = [float(r["ssim"]) for r in subset]
        psnrs = [float(r["psnr_db"]) for r in subset]

        ax1.plot(
            alphas, ssims, color=POOL_COLORS[pool], marker="o",
            markersize=5, linewidth=1.5, label=POOL_LABELS[pool],
        )
        ax2.plot(
            alphas, psnrs, color=POOL_COLORS[pool], marker="o",
            markersize=5, linewidth=1.5, label=POOL_LABELS[pool],
        )

    if mean_ssim is not None:
        ax1.axhline(
            y=mean_ssim, color="gray", linestyle=":",
            label=f"TRAIN mean ({mean_ssim:.3f})",
        )
    if mean_psnr is not None:
        ax2.axhline(
            y=mean_psnr, color="gray", linestyle=":",
            label=f"TRAIN mean ({mean_psnr:.1f} dB)",
        )

    for ax, ylabel, title in [
        (ax1, "SSIM", "Reconstruction Quality: SSIM"),
        (ax2, "PSNR (dB)", "Reconstruction Quality: PSNR"),
    ]:
        ax.set_xlabel("Relative noise level (\u03b1)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.text(0.5, 0.01, "Alpha 0: separately trained clean decoder; positive alpha: shared noise-aware decoder. TEST n=512.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_tradeoff(accuracy_rows, recon_rows, output_path):
    """Scatter plot: accuracy drop vs reconstruction SSIM.

    Each point is one (pool, precision, alpha) configuration.
    Point size is proportional to payload bytes; color by pool.
    Lower SSIM = lower reconstruction under the evaluated decoder; lower drop = less accuracy cost.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    # Build SSIM lookup from reconstruction results
    recon_lookup = {}
    for r in recon_rows:
        if r["decoder"] != "mean":
            key = (r["pool"], r["precision"], float(r["alpha"]))
            recon_lookup[key] = float(r["ssim"])

    for pool in POOLS:
        for r in accuracy_rows:
            if r["pool"] != pool:
                continue
            alpha = float(r["alpha"])
            precision = r["precision"]
            key = (pool, precision, alpha)
            if key not in recon_lookup:
                continue

            ssim = recon_lookup[key]
            drop = float(r["drop_pp"])
            payload = PAYLOAD_BYTES.get((pool, precision), 1000)
            size = max(20, payload / 200)
            marker = "o" if precision == "fp32" else "s"

            ax.scatter(
                drop, ssim, s=size, c=POOL_COLORS[pool],
                marker=marker, alpha=0.8, edgecolors="black", linewidth=0.5,
            )

    # Legend
    for pool in POOLS:
        ax.scatter(
            [], [], c=POOL_COLORS[pool], s=60, marker="o",
            label=POOL_LABELS[pool], edgecolors="black", linewidth=0.5,
        )
    ax.scatter([], [], marker="o", c="gray", s=40, label="FP32",
               edgecolors="black", linewidth=0.5)
    ax.scatter([], [], marker="s", c="gray", s=40, label="FP16",
               edgecolors="black", linewidth=0.5)

    ax.axvline(x=2.0, color="red", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(2.05, ax.get_ylim()[1] * 0.95, "2pp budget", color="red",
            fontsize=8, alpha=0.7, va="top")

    ax.set_xlabel("Accuracy drop (percentage points)", fontsize=11)
    ax.set_ylabel("Reconstruction SSIM (evaluated decoder)", fontsize=11)
    ax.set_title("Privacy\u2013Utility Trade-off (CIFAR-10 TEST)", fontsize=12)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_payload_vs_split(output_path):
    """Bar chart: transmitted tensor bytes per image across splits.

    Compares FP32 and FP16 with a reference line for raw RGB (3,072 bytes).
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    x = range(len(POOLS))
    width = 0.35

    fp32_bytes = [PAYLOAD_BYTES[(p, "fp32")] for p in POOLS]
    fp16_bytes = [PAYLOAD_BYTES[(p, "fp16")] for p in POOLS]

    rects1 = ax.bar([i - width/2 for i in x], fp32_bytes, width, label="FP32", color="#4c72b0")
    rects2 = ax.bar([i + width/2 for i in x], fp16_bytes, width, label="FP16", color="#55a868")

    # Raw RGB reference line (3,072 bytes)
    raw_bytes = PAYLOAD_BYTES[("raw", "uint8")]
    ax.axhline(y=raw_bytes, color="crimson", linestyle="--", linewidth=1.5, label=f"Raw RGB ({raw_bytes:,} B)")

    ax.set_ylabel("Payload bytes per image (log scale)", fontsize=11)
    ax.set_title("Transmission Payload Size by Split Depth", fontsize=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels([POOL_LABELS[p] for p in POOLS], rotation=15, ha="right", fontsize=9)
    ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", axis="y", alpha=0.3)

    # Annotate reductions on Pool 4 and Pool 5
    p5_fp16 = PAYLOAD_BYTES[("pool5", "fp16")]
    reduction = 100 * (1 - p5_fp16 / raw_bytes)
    ax.annotate(
        f"-{reduction:.1f}% vs raw",
        xy=(4 + width/2, p5_fp16),
        xytext=(4 + width/2, p5_fp16 * 0.4),
        ha="center", fontsize=8, color="#55a868", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#55a868", lw=1),
    )

    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")



def plot_latency_by_profile(network, output_path):
    """Clean HTTP median and p95 on laptop CPU; link shaping is emulated."""
    profiles = network["benchmark"]["profiles"]
    cases = ["raw_uint8"] + [f"{p}_fp16" for p in POOLS]
    labels = ["Raw RGB"] + [f"Pool {i} FP16" for i in range(1, 6)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    local = network["benchmark"]["cases"]["local"]["full_local"]["end_to_end_ms"]["p50"]
    for ax, profile in zip(axes.flat, profiles):
        values = network["benchmark"]["cases"][profile["name"]]
        medians = [values[c]["end_to_end_ms"]["p50"] for c in cases]
        p95 = [values[c]["end_to_end_ms"]["p95"] for c in cases]
        ax.bar(range(6), medians, color=["#777777"] + [POOL_COLORS[p] for p in POOLS])
        ax.scatter(range(6), p95, color="black", marker="_", s=100, label="p95")
        ax.axhline(local, color="gray", linestyle=":", label="Full local p50")
        ax.set_xticks(range(6), labels, rotation=25, ha="right", fontsize=8)
        title = profile["name"].replace("_", " ")
        if profile["mbps"] is not None:
            title += f" ({profile['mbps']} Mbps, +{profile['rtt_ms']} ms RTT)"
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("End-to-end latency (ms)")
        ax.legend(fontsize=8)
    fig.suptitle("Clean HTTP inference: p50 bars and p95 markers (100 requests/case)")
    fig.text(0.5, 0.01, "Laptop CPU; loopback with application delay emulation. No noisy HTTP measurements.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/vgg/main"),
        help="Directory containing accuracy_sweep.csv, reconstruction_metrics.csv, and run.json",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/vgg/main/figures"),
        help="Output directory for generated figures",
    )
    parser.add_argument("--http-results", type=Path, default=Path("results/networking/http_baseline/baseline.json"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Load data
    accuracy_rows = read_csv(args.results_dir / "accuracy_sweep.csv")
    recon_rows = read_csv(args.results_dir / "reconstruction_metrics.csv")
    with open(args.results_dir / "run.json", encoding="utf-8") as f:
        run_meta = json.load(f)
    clean_accuracy = run_meta["clean_accuracy"]

    # Generate figures
    plot_accuracy_vs_noise(
        accuracy_rows, clean_accuracy,
        args.output / "accuracy_vs_noise.png",
    )
    plot_reconstruction_vs_noise(
        recon_rows,
        args.output / "reconstruction_vs_noise.png",
    )
    plot_tradeoff(
        accuracy_rows, recon_rows,
        args.output / "tradeoff_scatter.png",
    )
    plot_payload_vs_split(
        args.output / "payload_vs_split.png",
    )

    with args.http_results.open() as stream:
        plot_latency_by_profile(json.load(stream), args.output / "latency_by_profile.png")

    print(f"All figures saved to {args.output}")


if __name__ == "__main__":
    main()
