"""Edge compute and HTTP transport for a SplitNet inference request."""
from dataclasses import dataclass
from http.client import HTTPConnection
import json
import time

import numpy as np
import torch

from splitnet.networking.transport import MEDIA_TYPE, WIRE_DTYPES, elapsed_ms, encode_request, preprocess, sync


@dataclass(frozen=True)
class NetworkProfile:
    """Application-level delay added around each HTTP exchange."""

    name: str
    mbps: float | None = None
    rtt_ms: float = 0.0

    def direction_delay(self, body_bytes: int) -> float:
        seconds = self.rtt_ms / 2000
        if self.mbps is not None:
            seconds += body_bytes * 8 / (self.mbps * 1_000_000)
        return seconds


PROFILES = {
    profile.name: profile
    for profile in (
        NetworkProfile("unshaped"),
        NetworkProfile("lan_like", mbps=100, rtt_ms=1),
        NetworkProfile("bandwidth_limited", mbps=5, rtt_ms=20),
        NetworkProfile("high_latency", mbps=100, rtt_ms=80),
    )
}


class EdgeClient:
    def __init__(self, model, device: torch.device, connection: HTTPConnection):
        self.model = model
        self.device = device
        self.connection = connection

    def health(self) -> dict:
        self.connection.request("GET", "/health")
        response = self.connection.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(f"Health check failed with HTTP {response.status}")
        return json.loads(payload)

    @torch.inference_mode()
    def infer(
        self, images: torch.Tensor, mode: str, precision: str, profile: NetworkProfile
    ) -> tuple[torch.Tensor, dict]:
        total_started = time.perf_counter()
        activation = images
        if mode != "raw":
            activation = self.model.edge(preprocess(images.to(self.device)), mode)
            sync(self.device)
        edge_ms = elapsed_ms(total_started)

        started = time.perf_counter()
        body, tensor_bytes = encode_request(activation, mode, precision)
        encode_ms = elapsed_ms(started)

        upload_delay = profile.direction_delay(len(body))
        if upload_delay:
            time.sleep(upload_delay)
        started = time.perf_counter()
        self.connection.request("POST", "/infer", body=body, headers={"Content-Type": MEDIA_TYPE})
        response = self.connection.getresponse()
        payload = response.read()
        http_ms = elapsed_ms(started)
        if response.status != 200:
            raise RuntimeError(f"Inference failed with HTTP {response.status}: {payload[:512]!r}")
        if response.getheader("Content-Type") != MEDIA_TYPE or len(payload) != images.size(0) * 10 * 4:
            raise RuntimeError("Invalid logits response")
        download_delay = profile.direction_delay(len(payload))
        if download_delay:
            time.sleep(download_delay)

        started = time.perf_counter()
        logits = torch.from_numpy(np.frombuffer(payload, dtype=WIRE_DTYPES["fp32"]).astype(np.float32))
        logits = logits.reshape(images.size(0), 10)
        decode_ms = elapsed_ms(started)
        end_to_end_ms = elapsed_ms(total_started)

        return logits, {
            "request_tensor_bytes": tensor_bytes,
            "request_body_bytes": len(body),
            "response_body_bytes": len(payload),
            "edge_compute_ms": edge_ms,
            "request_encode_ms": encode_ms,
            "cloud_decode_ms": float(response.getheader("X-Cloud-Decode-Ms")),
            "cloud_compute_ms": float(response.getheader("X-Cloud-Compute-Ms")),
            "cloud_encode_ms": float(response.getheader("X-Cloud-Encode-Ms")),
            "response_decode_ms": decode_ms,
            "http_ms": http_ms,
            "scheduled_link_delay_ms": (upload_delay + download_delay) * 1000,
            "end_to_end_ms": end_to_end_ms,
        }
