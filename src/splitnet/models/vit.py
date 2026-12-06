"""DeiT-Tiny split inference with a token-budget ladder (ViT extension).

Ported from ``src/notebooks/vit_extension.py`` (Anoushka's original run). The
boundary merger is copied unchanged, so the 196/147/98 rungs reproduce the
original experiment. The 49-token rung applies the same merger a second time
(196 -> 98 -> 49), because one bipartite step can remove at most half the
patch tokens.

Wire format: (budget + 1) tokens x 192 values, little-endian FP16, CLS first.
``timm`` is imported only when a model is built, so the merging, encoding and
cost helpers work (and are tested) with PyTorch alone.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL = "deit_tiny_patch16_224.fb_in1k"
SPLIT_AFTER_BLOCK = 6
EMBED_DIM = 192
PATCH_TOKENS = 196
BUDGETS = (196, 147, 98, 49)
WIRE_DTYPE = "<f2"


def payload_bytes(keep: int) -> int:
    """FP16 tensor bytes for a budget: patch tokens plus CLS, 192 values each."""
    return (keep + 1) * EMBED_DIM * 2


def merge_tokens(tokens: torch.Tensor, keep: int) -> torch.Tensor:
    """Single-boundary cosine bipartite averaging. Preserve CLS exactly.

    Copied unchanged from the original ViT experiment. Lightweight and
    ToMe-inspired; not ToMe's layerwise matching or proportional attention.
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


def merge_to_budget(tokens: torch.Tensor, keep: int) -> torch.Tensor:
    """Reduce 196 patch tokens to ``keep`` (49..196).

    Budgets of 98 or more use one merge step, exactly as the original run.
    Budgets below 98 merge to 98 first, then apply the same step again.
    """
    patches = tokens.shape[1] - 1
    if patches != PATCH_TOKENS:
        raise ValueError(f"Expected {PATCH_TOKENS} patch tokens, got {patches}")
    if keep >= patches // 2:
        return merge_tokens(tokens, keep)
    if keep < patches // 4:
        raise ValueError("Budgets below 49 patch tokens are not supported")
    return merge_tokens(merge_tokens(tokens, patches // 2), keep)


def encode(tokens: torch.Tensor) -> bytes:
    """One image's tokens (1, n, 192) -> FP16 little-endian bytes."""
    if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[2] != EMBED_DIM:
        raise ValueError("encode expects a single image of shape (1, n, 192)")
    return tokens.detach().cpu().numpy().astype(WIRE_DTYPE).tobytes()


def decode(body: bytes, transmitted_tokens: int) -> torch.Tensor:
    """FP16 bytes -> FP32 tensor (1, n, 192), validating the length."""
    if len(body) != transmitted_tokens * EMBED_DIM * 2:
        raise ValueError("Body length does not match the declared token count")
    array = np.frombuffer(body, dtype=WIRE_DTYPE).copy()
    return torch.from_numpy(array).reshape(1, transmitted_tokens, EMBED_DIM).float()


def wire_roundtrip(tokens: torch.Tensor) -> torch.Tensor:
    """Batch equivalent of encode -> decode (FP16 cast and back)."""
    return tokens.half().float()


class SplitViT(nn.Module):
    """Frozen DeiT-Tiny backbone, split after block 6, with a CIFAR-10 head."""

    def __init__(self, pretrained: bool = True, split: int = SPLIT_AFTER_BLOCK, backbone_weights: str | Path | None = None):
        super().__init__()
        # backbone_weights: a plain state-dict file (see export_backbone), for machines
        # without Hugging Face access such as the course cluster. Without timm, the
        # identical plain-PyTorch DeiT-Tiny in splitnet.models.deit_lite is used instead.
        try:
            import timm  # local import: only needed when a model is built

            self.backbone = timm.create_model(MODEL, pretrained=pretrained and backbone_weights is None, num_classes=0).eval()
            self.implementation = "timm"
        except ImportError:
            if pretrained and backbone_weights is None:
                raise SystemExit("timm is not installed: pass a local backbone file (python -m splitnet.models.vit on a machine with timm)")
            from splitnet.models.deit_lite import DeiTTiny

            self.backbone = DeiTTiny().eval()
            self.implementation = "deit_lite"
        if backbone_weights is not None:
            state = torch.load(backbone_weights, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=True)
        self.backbone.requires_grad_(False)
        self.split = split
        self.head = nn.Linear(self.backbone.num_features, 10)

    def edge(self, images: torch.Tensor) -> torch.Tensor:
        m = self.backbone
        tokens = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(images))))
        for block in m.blocks[: self.split]:
            tokens = block(tokens)
        return tokens

    def suffix(self, tokens: torch.Tensor) -> torch.Tensor:
        m = self.backbone
        for block in m.blocks[self.split :]:
            tokens = block(tokens)
        return m.forward_head(m.norm(tokens), pre_logits=True)

    def cloud(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.suffix(tokens))

    def forward(self, images: torch.Tensor, keep: int = PATCH_TOKENS) -> torch.Tensor:
        return self.cloud(merge_to_budget(self.edge(images), keep))

    def full(self, images: torch.Tensor) -> torch.Tensor:
        """Unsplit reference (also the raw-upload path: cloud runs everything)."""
        return self.head(self.backbone(images))


@torch.no_grad()
def edge_payload(model: SplitViT, image: torch.Tensor, keep: int) -> bytes:
    """Edge side for one preprocessed image (1, 3, 224, 224)."""
    return encode(merge_to_budget(model.edge(image), keep))


@torch.no_grad()
def cloud_infer(model: SplitViT, body: bytes, transmitted_tokens: int, device="cpu"):
    """Cloud side: bytes -> (logits[10], max-softmax confidence)."""
    logits = model.cloud(decode(body, transmitted_tokens).to(device))[0].float().cpu()
    confidence = float(torch.softmax(logits, dim=-1).max())
    return logits, confidence


def load_head(model: SplitViT, path: str | Path) -> str:
    """Load the fitted CIFAR-10 head; return its SHA256 file fingerprint."""
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.head.load_state_dict(state, strict=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backbone_sha256(model: SplitViT) -> str:
    """Same backbone fingerprint as the original run's run.json."""
    digest = hashlib.sha256()
    for name, tensor in model.backbone.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def export_backbone(path: str | Path) -> str:
    """Save the pretrained DeiT-Tiny backbone as a plain state dict; return its fingerprint."""
    model = SplitViT(pretrained=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.backbone.state_dict(), path)
    return backbone_sha256(model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export DeiT-Tiny backbone weights for offline machines")
    parser.add_argument("--export-backbone", default="checkpoints/deit_tiny_fb_in1k.pt")
    args = parser.parse_args()
    print("saved", args.export_backbone, "backbone_state_sha256", export_backbone(args.export_backbone))
