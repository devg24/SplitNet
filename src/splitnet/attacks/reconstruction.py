"""Activation perturbation, reconstruction decoder, and image quality metrics."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def transmit(activation, scale, alpha, precision, *, noise=None):
    """Apply training-calibrated noise before simulating the wire dtype."""
    if alpha:
        activation = activation + (alpha * scale) * noise
    return activation.half().float() if precision == "fp16" else activation


class ReconstructionDecoder(nn.Module):
    """Map a pool's activation and the known noise level to a 32x32 RGB image."""

    def __init__(self, shape, width=32):
        super().__init__()
        channels, size, _ = shape
        # Project deep spatial inputs to at least 4x4 before upsampling.
        factor = max(1, 4 // size)
        self.project = nn.Sequential(
            nn.Conv2d(channels + 1, width * factor**2, 1),
            nn.PixelShuffle(factor),
            nn.ReLU(),
        )
        size *= factor
        layers = []
        while size < 32:
            layers.extend((nn.Conv2d(width, width * 4, 3, padding=1), nn.PixelShuffle(2), nn.ReLU()))
            size *= 2
        self.upsample = nn.Sequential(*layers)
        self.rgb = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, activation, alpha):
        batch, _, height, width = activation.shape
        noise_level = activation.new_full((batch, 1, height, width), alpha)
        features = self.project(torch.cat((activation, noise_level), dim=1))
        return self.rgb(self.upsample(features)).sigmoid()


def image_metrics(prediction, target):
    """Return per-image MSE, PSNR (dB), and RGB channel-averaged SSIM at range 1."""
    mse = (prediction - target).square().mean(dim=(1, 2, 3))
    psnr = -10 * mse.clamp_min(1e-12).log10()

    # Wang et al.'s 11x11 Gaussian window, sigma=1.5, valid spatial windows.
    points = torch.arange(-5, 6, device=prediction.device, dtype=prediction.dtype)
    gaussian = (-points.square() / (2 * 1.5**2)).exp()
    gaussian /= gaussian.sum()
    channels = prediction.shape[1]
    horizontal = gaussian.view(1, 1, 1, 11).repeat(channels, 1, 1, 1)
    vertical = horizontal.transpose(2, 3).contiguous()

    def smooth(image):
        return F.conv2d(F.conv2d(image, horizontal, groups=channels), vertical, groups=channels)

    mean_x, mean_y = smooth(prediction), smooth(target)
    var_x = (smooth(prediction.square()) - mean_x.square()).clamp_min(0)
    var_y = (smooth(target.square()) - mean_y.square()).clamp_min(0)
    covariance = smooth(prediction * target) - mean_x * mean_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (var_x + var_y + c2)
    )
    return torch.stack((mse, psnr, ssim.mean(dim=(1, 2, 3))), dim=1)


def noise_levels(accuracies, clean_correct, count, budget_pp=2.0):
    """Keep the smallest, middle, and largest positive levels within budget at every split."""
    min_correct = clean_correct - math.floor(count * budget_pp / 100 + 1e-9)
    feasible = sorted(alpha for alpha, worst_correct in accuracies.items() if alpha and worst_correct >= min_correct)
    if len(feasible) < 3:
        raise ValueError("Fewer than three positive noise levels meet the validation accuracy budget")
    return [0.0, feasible[0], feasible[len(feasible) // 2], feasible[-1]]
