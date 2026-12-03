"""Edge vs cloud parameters and multiply-accumulates (MACs) for every split.

Pure arithmetic, no weights or data needed:

    python -m splitnet.analysis.compute_cost      # writes results/compute/split_costs.csv

MACs count convolutions, linear layers and attention matrix products for one
image. Batch norm, layer norm, activations, pooling, softmax and token merging
are omitted (each is small next to the counted layers). Parameters exclude
non-trainable buffers such as BN running statistics.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from torch import nn

from splitnet.models.vgg import POOL_INDICES, CifarVGG11BN

# DeiT-Tiny (patch 16, 224x224): 196 patches + CLS, width 192, 12 blocks, MLP 4x.
VIT_D, VIT_BLOCKS, VIT_MLP, VIT_PATCH_PIXELS, VIT_PATCHES = 192, 12, 4, 3 * 16 * 16, 196


def vgg_costs():
    """Rows for VGG11-BN on a 32x32 input, one per pooling split."""
    model = CifarVGG11BN()
    layer_params, layer_macs, size = [], [], 32
    for layer in model.features:
        params = sum(p.numel() for p in layer.parameters())
        macs = 0
        if isinstance(layer, nn.Conv2d):
            k = layer.kernel_size[0] * layer.kernel_size[1]
            macs = layer.out_channels * layer.in_channels * k * size * size  # padding=1 keeps size
        elif isinstance(layer, nn.MaxPool2d):
            size //= 2
        layer_params.append(params)
        layer_macs.append(macs)
    head_params = sum(p.numel() for p in model.classifier.parameters())
    head_macs = sum(l.in_features * l.out_features for l in model.classifier if isinstance(l, nn.Linear))
    total_params = sum(layer_params) + head_params
    total_macs = sum(layer_macs) + head_macs
    rows = []
    for pool, index in POOL_INDICES.items():
        edge_params, edge_macs = sum(layer_params[: index + 1]), sum(layer_macs[: index + 1])
        rows.append(_row("vgg11_bn", pool, "", edge_params, total_params - edge_params, edge_macs, total_macs - edge_macs))
    return rows, total_params


def vit_block_params(d=VIT_D, mlp=VIT_MLP):
    norms = 2 * (2 * d)
    attention = (d * 3 * d + 3 * d) + (d * d + d)
    feed_forward = (d * mlp * d + mlp * d) + (mlp * d * d + d)
    return norms + attention + feed_forward


def vit_block_macs(tokens, d=VIT_D, mlp=VIT_MLP):
    """qkv + QK^T + attention x V + output projection + two MLP layers."""
    return tokens * d * 3 * d + 2 * tokens * tokens * d + tokens * d * d + 2 * tokens * d * mlp * d


def vit_param_total(classes=10, d=VIT_D):
    embed = VIT_PATCH_PIXELS * d + d + d + (VIT_PATCHES + 1) * d  # patch conv + bias, CLS, positions
    return embed + VIT_BLOCKS * vit_block_params(d) + 2 * d + d * classes + classes


def vit_costs(split=6, budgets=(196, 147, 98, 49), classes=10):
    d = VIT_D
    embed_params = VIT_PATCH_PIXELS * d + d + d + (VIT_PATCHES + 1) * d
    embed_macs = VIT_PATCHES * VIT_PATCH_PIXELS * d
    edge_params = embed_params + split * vit_block_params(d)
    cloud_params = (VIT_BLOCKS - split) * vit_block_params(d) + 2 * d + d * classes + classes
    edge_macs = embed_macs + split * vit_block_macs(VIT_PATCHES + 1)
    rows = []
    for keep in budgets:
        cloud_macs = (VIT_BLOCKS - split) * vit_block_macs(keep + 1) + d * classes
        rows.append(_row("deit_tiny", f"block{split}", keep, edge_params, cloud_params, edge_macs, cloud_macs))
    return rows


def _row(model, split, budget, edge_params, cloud_params, edge_macs, cloud_macs):
    return dict(
        model=model, split=split, patch_tokens=budget,
        edge_params=edge_params, cloud_params=cloud_params,
        edge_params_pct=round(100 * edge_params / (edge_params + cloud_params), 1),
        edge_mmacs=round(edge_macs / 1e6, 2), cloud_mmacs=round(cloud_macs / 1e6, 2),
        edge_macs_pct=round(100 * edge_macs / (edge_macs + cloud_macs), 1),
    )


def main():
    parser = argparse.ArgumentParser(description="Edge/cloud compute split table")
    parser.add_argument("--output", default="results/compute/split_costs.csv")
    args = parser.parse_args()
    rows, vgg_total = vgg_costs()
    rows += vit_costs()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"VGG11-BN parameters: {vgg_total:,}; DeiT-Tiny (10-class head): {vit_param_total():,}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
