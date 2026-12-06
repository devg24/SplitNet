"""Request cases shared by the netem edge client and cloud server.

One request carries one image. Headers name the model and the case; the body
is the exact bytes the edge would put on the wire:

  model  case         body
  vgg    raw          uint8 RGB, 32x32x3 (HWC, as CIFAR-10 stores it), 3,072 B
  vgg    pool5-fp16   activation after that pool, FP16/FP32 little-endian
  vit    raw          uint8 RGB, 32x32x3, 3,072 B (the cloud resizes to 224)
  vit    98           CLS + 98 merged patch tokens, FP16 (see splitnet.models.vit)

``local`` cases never touch the network: the edge runs the whole model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

import splitnet.models.vit as vitmod
from splitnet.networking.transport import SAMPLE_SHAPES, preprocess

VGG_POOLS = ("pool1", "pool2", "pool3", "pool4", "pool5")
VGG_CASES = ("raw", *[f"{p}-{q}" for p in VGG_POOLS for q in ("fp16", "fp32")], "local")
VIT_CASES = ("raw", *[str(b) for b in vitmod.BUDGETS], "local")
RAW_SHAPE = (32, 32, 3)
WIRE = {"fp16": "<f2", "fp32": "<f4"}


@dataclass
class Models:
    """Whatever models this process serves; loaded once."""

    vgg: object | None = None
    vit: object | None = None
    vit_transform: object | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


def load_models(which: str, vgg_checkpoint: str, vit_head: str, device: str = "cpu", random_weights: bool = False,
                backbone_weights: str | None = None) -> Models:
    """``random_weights`` is for smoke tests only: it skips every download."""
    models = Models(device=torch.device(device))
    if which in ("vgg", "both"):
        from splitnet.models.vgg import CifarVGG11BN, load_model

        models.vgg = CifarVGG11BN().eval().to(device) if random_weights else load_model(vgg_checkpoint, models.device)
    if which in ("vit", "both"):
        net = vitmod.SplitViT(pretrained=not random_weights, backbone_weights=None if random_weights else backbone_weights)
        if not random_weights:
            vitmod.load_head(net, vit_head)
        models.vit = net.eval().to(device)
        try:
            from timm.data import create_transform, resolve_model_data_config

            models.vit_transform = create_transform(**resolve_model_data_config(net.backbone), is_training=False)
        except ImportError:
            models.vit_transform = None  # plain-PyTorch preprocessing (timing only), see deit_lite
    return models


def vit_input(models: Models, image_hwc: np.ndarray) -> torch.Tensor:
    """Same preprocessing as torchvision's CIFAR10 + timm eval transform.

    Without timm/Pillow, falls back to deit_lite.preprocess_uint8 (close, not identical).
    """
    if models.vit_transform is None:
        from splitnet.models.deit_lite import preprocess_uint8

        return preprocess_uint8(image_hwc).to(models.device)
    from PIL import Image

    return models.vit_transform(Image.fromarray(image_hwc)).unsqueeze(0).to(models.device)


def vgg_input(models: Models, image_hwc: np.ndarray) -> torch.Tensor:
    chw = torch.from_numpy(np.ascontiguousarray(image_hwc.transpose(2, 0, 1))).unsqueeze(0)
    return preprocess(chw.to(models.device))


@torch.inference_mode()
def edge_encode(models: Models, model: str, case: str, image_hwc: np.ndarray) -> bytes:
    """Edge side: image -> wire bytes for a network case."""
    if case == "raw":
        return np.ascontiguousarray(image_hwc, dtype=np.uint8).tobytes()
    if model == "vgg":
        pool, precision = case.split("-")
        activation = models.vgg.edge(vgg_input(models, image_hwc), pool)
        return activation.cpu().numpy().astype(WIRE[precision]).tobytes()
    if model == "vit":
        return vitmod.edge_payload(models.vit, vit_input(models, image_hwc), int(case))
    raise ValueError(f"Unknown model {model}")


@torch.inference_mode()
def local_logits(models: Models, model: str, image_hwc: np.ndarray) -> torch.Tensor:
    """Full-local control: the edge runs everything, nothing is sent."""
    if model == "vgg":
        return models.vgg(vgg_input(models, image_hwc))[0].float().cpu()
    return models.vit.full(vit_input(models, image_hwc))[0].float().cpu()


def expected_body_bytes(model: str, case: str) -> int:
    if case == "raw":
        return int(np.prod(RAW_SHAPE))
    if model == "vgg":
        pool, precision = case.split("-")
        return int(np.prod(SAMPLE_SHAPES[pool])) * (2 if precision == "fp16" else 4)
    return vitmod.payload_bytes(int(case))


@torch.inference_mode()
def cloud_infer(models: Models, model: str, case: str, body: bytes) -> tuple[torch.Tensor, float]:
    """Cloud side: wire bytes -> (logits[10], compute ms). Validates the length."""
    if case == "local" or (model == "vgg" and case not in VGG_CASES) or (model == "vit" and case not in VIT_CASES):
        raise ValueError(f"Unknown case {model}/{case}")
    if len(body) != expected_body_bytes(model, case):
        raise ValueError("Body length does not match the case")
    started = time.perf_counter()
    if case == "raw":
        image = np.frombuffer(body, dtype=np.uint8).reshape(RAW_SHAPE)
        if model == "vgg":
            logits = models.vgg(vgg_input(models, image))
        else:
            logits = models.vit.full(vit_input(models, image))
    elif model == "vgg":
        pool, precision = case.split("-")
        array = np.frombuffer(body, dtype=WIRE[precision]).astype(np.float32)
        if not np.isfinite(array).all():
            raise ValueError("Non-finite activation")
        tensor = torch.from_numpy(array).reshape(1, *SAMPLE_SHAPES[pool]).to(models.device)
        logits = models.vgg.cloud(tensor, pool)
    else:
        tensor = vitmod.decode(body, int(case) + 1).to(models.device)
        logits = models.vit.cloud(tensor)
    logits = logits[0].float().cpu()
    return logits, (time.perf_counter() - started) * 1000
