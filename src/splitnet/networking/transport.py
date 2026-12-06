"""Wire format and preprocessing shared by the edge and cloud."""
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2471, 0.2435, 0.2616)


def checksum(path: Path | str) -> str:
    path = Path(path)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()

MEAN_TENSOR = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD_TENSOR = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)

MEDIA_TYPE = "application/octet-stream"
MAX_BATCH = 128
MAX_METADATA_BYTES = 512
SAMPLE_SHAPES = {
    "raw": (3, 32, 32),
    "pool1": (64, 16, 16),
    "pool2": (128, 8, 8),
    "pool3": (256, 4, 4),
    "pool4": (512, 2, 2),
    "pool5": (512, 1, 1),
}
WIRE_DTYPES = {"uint8": np.dtype("u1"), "fp16": np.dtype("<f2"), "fp32": np.dtype("<f4")}
MAX_BODY_BYTES = 4 + MAX_METADATA_BYTES + MAX_BATCH * math.prod(SAMPLE_SHAPES["pool1"]) * 4


def preprocess(images: torch.Tensor) -> torch.Tensor:
    mean = MEAN_TENSOR.to(images.device)
    std = STD_TENSOR.to(images.device)
    return (images.to(torch.float32).div(255) - mean) / std


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def encode_request(tensor: torch.Tensor, mode: str, precision: str) -> tuple[bytes, int]:
    metadata = json.dumps(
        {"mode": mode, "dtype": precision, "shape": list(tensor.shape)},
        separators=(",", ":"),
    ).encode("ascii")
    payload = tensor.detach().cpu().numpy().astype(WIRE_DTYPES[precision], copy=False).tobytes()
    return struct.pack("!I", len(metadata)) + metadata + payload, len(payload)


def decode_request(body: bytes | bytearray) -> tuple[str, torch.Tensor]:
    if len(body) < 4:
        raise ValueError("Missing metadata length")
    (size,) = struct.unpack_from("!I", body)
    if not 0 < size <= MAX_METADATA_BYTES or len(body) < 4 + size:
        raise ValueError("Invalid metadata length")
    metadata = json.loads(body[4:4 + size])
    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object")
    mode, precision, shape = (metadata.get(key) for key in ("mode", "dtype", "shape"))
    if not isinstance(mode, str) or mode not in SAMPLE_SHAPES:
        raise ValueError("Invalid inference mode")
    allowed = ("uint8",) if mode == "raw" else ("fp16", "fp32")
    if precision not in allowed:
        raise ValueError("Invalid dtype for inference mode")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or any(type(dim) is not int for dim in shape)
        or not 1 <= shape[0] <= MAX_BATCH
        or tuple(shape[1:]) != SAMPLE_SHAPES[mode]
    ):
        raise ValueError("Invalid tensor shape for inference mode")
    dtype = WIRE_DTYPES[precision]
    offset = 4 + size
    if len(body) - offset != math.prod(shape) * dtype.itemsize:
        raise ValueError("Tensor length does not match shape and dtype")
    array = np.frombuffer(body, dtype=dtype, offset=offset)
    if mode != "raw" and not np.isfinite(array).all():
        raise ValueError("Activation contains non-finite values")
    # Copy into writable native-endian memory and restore FP32 for the cloud.
    native_dtype = np.uint8 if mode == "raw" else np.float32
    return mode, torch.from_numpy(array.astype(native_dtype).reshape(shape))
