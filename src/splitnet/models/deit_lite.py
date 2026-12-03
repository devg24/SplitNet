"""DeiT-Tiny in plain PyTorch, for machines without timm (the course cluster).

Same parameter names as ``timm``'s ``deit_tiny_patch16_224``, so it loads the
same state-dict file and gives the same backbone fingerprint, and the same
methods ``splitnet.models.vit.SplitViT`` calls (``patch_embed``, ``_pos_embed``,
``patch_drop``, ``norm_pre``, ``blocks``, ``norm``, ``forward_head``).
Tests check its outputs against timm with identical weights.

``preprocess_uint8`` resizes with PyTorch's antialiased bicubic instead of
PIL's, so pixel values differ slightly from the timm/PIL pipeline. It is used
only where Pillow is unavailable, i.e. for timing, never for reported accuracy.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D, HEADS, DEPTH, MLP, PATCH, IMAGE = 192, 3, 12, 4, 16, 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, D, PATCH, PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)  # timm uses the same fused kernel
        return self.proj(x.transpose(1, 2).reshape(b, n, D))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D, MLP * D)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(MLP * D, D)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(D, eps=1e-6)
        self.mlp = Mlp()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class DeiTTiny(nn.Module):
    num_features = D

    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.zeros(1, (IMAGE // PATCH) ** 2 + 1, D))
        self.patch_embed = PatchEmbed()
        self.patch_drop = nn.Identity()
        self.norm_pre = nn.Identity()
        self.blocks = nn.Sequential(*[Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(D, eps=1e-6)

    def _pos_embed(self, x):
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        return x + self.pos_embed

    def forward_head(self, x, pre_logits: bool = True):
        return x[:, 0]

    def forward(self, images):
        x = self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(images))))
        return self.forward_head(self.norm(self.blocks(x)), pre_logits=True)


def preprocess_uint8(image_hwc) -> torch.Tensor:
    """uint8 32x32x3 -> normalized (1, 3, 224, 224): resize short side to 248, center crop 224."""
    x = torch.from_numpy(np.array(image_hwc, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).float() / 255
    x = F.interpolate(x, size=(248, 248), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    top = (248 - IMAGE) // 2
    x = x[:, :, top:top + IMAGE, top:top + IMAGE]
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std
