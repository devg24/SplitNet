"""Same image quality metrics as the main SplitNet reconstruction experiment."""
import torch
from torch.nn import functional as F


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
