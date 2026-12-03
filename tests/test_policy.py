"""Policy logic checks (no network, no weights)."""
import numpy as np
import pytest

from splitnet.networking.policy import BandwidthPolicy, EscalationPolicy, FixedPolicy, LinkEstimator, StageTimes, parse_policy
from splitnet.models.vit import payload_bytes


def calibrated(mbps, base_ms=20.0):
    link = LinkEstimator(alpha=1.0)
    link.update(recv_bytes=int(mbps * 1000 * 100 / 8), recv_ms=100.0, network_ms=base_ms + 100.0)  # 100 ms at mbps
    times = StageTimes(alpha=1.0)
    for b in (49, 98, 147, 196):
        times.update(b, edge_ms=10.0, server_ms=5.0)
    return link, times


def test_estimator_recovers_rate_and_base():
    link, _ = calibrated(5.0, base_ms=20.0)
    assert link.mbps == pytest.approx(5.0)
    assert link.base_ms == pytest.approx(20.0)
    assert link.transfer_ms(payload_bytes(98)) == pytest.approx(20.0 + 38_016 * 8 / 5000)


def test_small_bodies_give_no_throughput_sample():
    link = LinkEstimator()
    link.update(recv_bytes=1_000, recv_ms=1.0, network_ms=5.0)
    assert link.mbps is None and link.base_ms == 4.0  # network time minus body transfer


def test_fast_link_falls_back_to_a_lower_bound():
    link = LinkEstimator(alpha=1.0)
    link.update(recv_bytes=0, recv_ms=0.0, network_ms=8.0, request_bytes=75_648)
    assert link.mbps == pytest.approx(75_648 * 8 / 8000)


def test_bandwidth_policy_picks_largest_fitting_budget():
    policy = BandwidthPolicy(deadline_ms=100)
    fast = calibrated(100.0)
    slow = calibrated(5.0)
    very_slow = calibrated(1.0)
    assert policy.choose(*fast) == 196            # 196 tokens ~6 ms on the wire
    assert policy.choose(*slow) == 98             # 196 ~121 ms, 147 ~91+35 > 100, 98 ~61+35 = 96
    assert policy.choose(*very_slow) == 49        # nothing fits: smallest
    assert policy.choose(LinkEstimator(), StageTimes()) == 98  # uncalibrated: start rung


def test_escalation_only_below_threshold_and_below_196():
    policy = EscalationPolicy(deadline_ms=100, threshold=0.6)
    assert policy.escalate(98, 0.59) and not policy.escalate(98, 0.61) and not policy.escalate(196, 0.1)
    assert not FixedPolicy(98).escalate(98, 0.0)


def test_parse_policy():
    assert parse_policy("fixed:147").budget == 147
    assert parse_policy("bandwidth:80").deadline_ms == 80
    p = parse_policy("escalate:100:0.62")
    assert (p.deadline_ms, p.threshold) == (100, 0.62)
    with pytest.raises(ValueError):
        parse_policy("fixed:100")
