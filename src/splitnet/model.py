"""CIFAR-10 VGG11-BN checkpoint-compatible architecture and split utilities.

Architecture matches the model used in:
https://github.com/huyvnphan/PyTorch_CIFAR10/blob/master/cifar10_models/vgg.py
The CIFAR version uses 1x1 adaptive pooling and 10 output classes.
"""

from pathlib import Path

import torch
from torch import nn


# VGG11-BN feature indices (0-based); each points to a MaxPool2d layer.
POOL_INDICES = {"pool1": 3, "pool2": 7, "pool3": 14, "pool4": 21, "pool5": 28}
EXPERIMENT_SPLITS = ("pool1", "pool3", "pool5")


class CifarVGG11BN(nn.Module):
    def __init__(self):
        super().__init__()
        configuration = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
        blocks = []
        channels = 3
        for item in configuration:
            if item == "M":
                blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                blocks.extend(
                    [nn.Conv2d(channels, item, 3, padding=1), nn.BatchNorm2d(item), nn.ReLU(inplace=True)]
                )
                channels = item
        self.features = nn.Sequential(*blocks)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 10),
        )

    def finish(self, features: torch.Tensor) -> torch.Tensor:
        features = self.avgpool(features)
        return self.classifier(torch.flatten(features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.finish(self.features(x))

    def edge(self, x: torch.Tensor, pool: str) -> torch.Tensor:
        index = POOL_INDICES[pool]
        return self.features[: index + 1](x)

    def cloud(self, received_activation: torch.Tensor, pool: str) -> torch.Tensor:
        index = POOL_INDICES[pool]
        remaining = self.features[index + 1 :](received_activation)
        return self.finish(remaining)


def load_model(checkpoint: str | Path, device: torch.device) -> CifarVGG11BN:
    """Load only a trusted, upstream weights-only checkpoint (no arbitrary pickle objects)."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing {checkpoint}. Download the original repository's vgg11_bn.pt "
            "and place it in checkpoints/. See README.md."
        )
    model = CifarVGG11BN()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # The original vgg11_bn.pt is a flat state dictionary, not a Lightning checkpoint.
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()
