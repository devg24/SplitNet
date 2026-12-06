"""Token-budget policies for the ViT ladder (Artic-inspired, Tier 2).

Artic (arXiv 2602.12641) adapts what a sender transmits to an AI receiver in
two ways. Its bitrate never exceeds what congestion control says the link
carries, and ReCapABR uses the receiving model's confidence to decide whether
more quality is worth sending. Our counterparts on the token ladder:

* ``BandwidthPolicy`` (the congestion-control cap): pick the largest token
  budget whose predicted latency fits a deadline, using a bandwidth estimate
  the edge measures itself. No oracle link profile.
* ``EscalationPolicy`` (the confidence signal): start from the bandwidth
  choice; if the cloud's confidence on *this* image is below a threshold,
  resend the same image at 196 tokens. ReCapABR uses confidence on recent video
  frames to steer later frames, which works because consecutive frames look
  alike. CIFAR-10 TEST images are independent, so one image's confidence says
  nothing about the next; per-image escalation is the faithful analogue here.
* ``FixedPolicy``: always the same budget (baselines).

Everything here is plain Python so it can be tested without a network.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from splitnet.models.vit import BUDGETS, payload_bytes

LADDER = tuple(sorted(BUDGETS))  # 49, 98, 147, 196
MIN_SAMPLE_BYTES = 4_000  # bodies smaller than this give no usable throughput sample


@dataclass
class LinkEstimator:
    """Uplink throughput and base latency, learned from completed requests.

    Throughput comes from the server's X-Recv-Bytes / X-Recv-Ms (the body's
    arrival after its first chunk), smoothed with an EWMA. Base latency is the
    windowed minimum of what remains of the network time once the body's
    transfer is removed: propagation, the first chunk and the response.
    """

    alpha: float = 0.3
    mbps: float | None = None
    _base: deque = field(default_factory=lambda: deque(maxlen=20))

    def update(self, recv_bytes: int, recv_ms: float, network_ms: float, request_bytes: int = 0) -> None:
        sample = None
        if recv_bytes >= MIN_SAMPLE_BYTES and recv_ms > 0.05:
            sample = recv_bytes * 8 / (recv_ms * 1000)  # Mbit/s, direct
        elif request_bytes >= MIN_SAMPLE_BYTES and network_ms > 0:
            # The body arrived in one read (fast link): fall back to a lower bound.
            sample = request_bytes * 8 / (network_ms * 1000)
        if sample is not None:
            self.mbps = sample if self.mbps is None else self.alpha * sample + (1 - self.alpha) * self.mbps
        self._base.append(max(network_ms - recv_ms, 0.0))

    @property
    def base_ms(self) -> float | None:
        return min(self._base) if self._base else None

    def transfer_ms(self, nbytes: int) -> float | None:
        if self.mbps is None or self.base_ms is None:
            return None
        return self.base_ms + nbytes * 8 / (self.mbps * 1000)


@dataclass
class StageTimes:
    """EWMA of edge and server milliseconds per budget (compute is budget-dependent)."""

    alpha: float = 0.3
    edge: dict = field(default_factory=dict)
    server: dict = field(default_factory=dict)

    def update(self, budget: int, edge_ms: float, server_ms: float) -> None:
        for table, value in ((self.edge, edge_ms), (self.server, server_ms)):
            table[budget] = value if budget not in table else self.alpha * value + (1 - self.alpha) * table[budget]

    def known(self, budget: int) -> bool:
        return budget in self.edge


class FixedPolicy:
    def __init__(self, budget: int):
        if budget not in LADDER:
            raise ValueError(f"Budget must be one of {LADDER}")
        self.budget = budget
        self.name = f"fixed-{budget}"

    def choose(self, link: LinkEstimator, times: StageTimes) -> int:
        return self.budget

    def escalate(self, budget: int, confidence: float) -> bool:
        return False


class BandwidthPolicy:
    """Largest budget whose predicted end-to-end latency fits ``deadline_ms``."""

    def __init__(self, deadline_ms: float, start: int = 98):
        self.deadline_ms = deadline_ms
        self.start = start
        self.name = f"bandwidth-{deadline_ms:g}ms"

    def predict_ms(self, budget: int, link: LinkEstimator, times: StageTimes) -> float | None:
        transfer = link.transfer_ms(payload_bytes(budget))
        if transfer is None or not times.known(budget):
            return None
        return times.edge[budget] + transfer + times.server[budget]

    def choose(self, link: LinkEstimator, times: StageTimes) -> int:
        predictions = {b: self.predict_ms(b, link, times) for b in LADDER}
        if any(p is None for p in predictions.values()):
            return self.start  # not calibrated yet
        fitting = [b for b, p in predictions.items() if p <= self.deadline_ms]
        return max(fitting) if fitting else min(LADDER)

    def escalate(self, budget: int, confidence: float) -> bool:
        return False


class EscalationPolicy(BandwidthPolicy):
    """Bandwidth choice, then resend at 196 when the cloud is unsure of this image."""

    def __init__(self, deadline_ms: float, threshold: float, start: int = 98):
        super().__init__(deadline_ms, start)
        self.threshold = threshold
        self.name = f"escalate-{deadline_ms:g}ms-t{threshold:g}"

    def escalate(self, budget: int, confidence: float) -> bool:
        return budget < max(LADDER) and confidence < self.threshold


def parse_policy(spec: str):
    """``fixed:98`` | ``bandwidth:100`` | ``escalate:100:0.62``."""
    kind, *values = spec.split(":")
    if kind == "fixed" and len(values) == 1:
        return FixedPolicy(int(values[0]))
    if kind == "bandwidth" and len(values) == 1:
        return BandwidthPolicy(float(values[0]))
    if kind == "escalate" and len(values) == 2:
        return EscalationPolicy(float(values[0]), float(values[1]))
    raise ValueError(f"Bad policy spec {spec!r}")
