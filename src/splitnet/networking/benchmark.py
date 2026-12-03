"""Edge client for the netem testbed (runs in the ``edge`` container).

Link shaping is done outside this program with ``tc netem`` (see src/splitnet/networking/testbed/), so
every millisecond recorded here comes from real packets; nothing sleeps.

Static profiles (one shaped profile per invocation, all cases interleaved):

    python -m splitnet.networking.benchmark static --label bandwidth_limited --models both

Live policy run on a bandwidth trace (the client starts the trace replayer
after its warm-up, so every policy sees the trace from the same point):

    python -m splitnet.networking.benchmark policy --policy escalate:100:0.62 \
        --trace src/splitnet/networking/testbed/traces/step_test.csv --delay-ms 10 --label step_test
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import torch

from splitnet.data import CIFAR10Dataset
from splitnet.networking.cases import VGG_CASES, VIT_CASES, edge_encode, load_models, local_logits
from splitnet.networking.policy import LinkEstimator, StageTimes, parse_policy
from splitnet.models.vit import payload_bytes


class Cloud:
    """One keep-alive HTTP connection to the cloud container."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.connection = HTTPConnection(host, port, timeout=60)
        self.connection.connect()
        # Headers and body go out as separate writes; without TCP_NODELAY, Nagle's
        # algorithm plus delayed ACKs adds ~40 ms to every request.
        self.connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def ping_ms(self) -> float:
        started = time.perf_counter()
        self.connection.request("GET", "/ping")
        response = self.connection.getresponse()
        response.read()
        return (time.perf_counter() - started) * 1000

    def health(self) -> dict:
        self.connection.request("GET", "/health")
        return json.loads(self.connection.getresponse().read())

    def infer(self, model: str, case: str, body: bytes, image_index: int | None = None):
        headers = {"X-Model": model, "X-Case": case, "Content-Type": "application/octet-stream"}
        if image_index is not None:
            headers["X-Image"] = str(image_index)  # used only by the T4-replay server
        self.connection.request("POST", "/infer", body, headers)
        response = self.connection.getresponse()
        payload = response.read()
        if response.status != 200 or len(payload) != 40:
            raise RuntimeError(f"Cloud error {response.status}: {payload[:200]!r}")
        headers = {k: float(response.getheader(h)) for k, h in (
            ("confidence", "X-Confidence"), ("compute_ms", "X-Compute-Ms"), ("server_ms", "X-Server-Ms"),
            ("recv_ms", "X-Recv-Ms"), ("recv_bytes", "X-Recv-Bytes"))}
        return np.frombuffer(payload, dtype="<f4").copy(), headers


def timed_request(cloud: Cloud, models, model: str, case: str, image: np.ndarray, image_index: int | None = None) -> dict:
    """One end-to-end request: edge compute + encode, network, cloud, response."""
    started = time.perf_counter()
    if case == "local":
        logits = local_logits(models, model, image).numpy()
        total = (time.perf_counter() - started) * 1000
        return dict(logits=logits, total_ms=total, edge_ms=total, network_ms=0.0, server_ms=0.0, compute_ms=0.0,
                    recv_ms=0.0, recv_bytes=0, request_bytes=0,
                    confidence=float(torch.softmax(torch.from_numpy(logits), -1).max()))
    body = edge_encode(models, model, case, image)
    edge_ms = (time.perf_counter() - started) * 1000
    logits, headers = cloud.infer(model, case, body, image_index)
    total = (time.perf_counter() - started) * 1000
    return dict(logits=logits, total_ms=total, edge_ms=edge_ms, network_ms=total - edge_ms - headers["server_ms"],
                request_bytes=len(body), **{k: v for k, v in headers.items()})


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def setup(args):
    torch.set_num_threads(args.threads)
    models = load_models(args.models, args.vgg_checkpoint, args.vit_head, device="cpu", random_weights=args.random_weights)
    test = CIFAR10Dataset(args.data, train=False, download=False)
    cloud = Cloud(args.host, args.port)
    return models, test, cloud


def run_static(args):
    models, test, cloud = setup(args)
    cases = [("vgg", c) for c in VGG_CASES if args.models in ("vgg", "both")]
    cases += [("vit", c) for c in VIT_CASES if args.models in ("vit", "both")]
    pings = [cloud.ping_ms() for _ in range(args.pings)]
    for model, case in cases:  # warm-up, not recorded
        for i in range(args.warmup):
            timed_request(cloud, models, model, case, test.data[args.start + i], args.start + i)
    rng = random.Random(args.seed)
    rows = []
    for offset in range(args.requests):
        index = args.start + offset
        order = cases.copy()
        rng.shuffle(order)  # interleave so slow drift cannot favour one case
        for model, case in order:
            r = timed_request(cloud, models, model, case, test.data[index], index)
            rows.append(dict(
                label=args.label, model=model, case=case, image=index, target=test.targets[index],
                correct=int(int(np.argmax(r["logits"])) == test.targets[index]),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "logits"},
            ))
    out = Path(args.output) / args.label
    save_csv(out / "requests.csv", rows)
    summary = []
    for model, case in cases:
        values = np.array([r["total_ms"] for r in rows if r["model"] == model and r["case"] == case])
        bytes_ = [r["request_bytes"] for r in rows if r["model"] == model and r["case"] == case][0]
        summary.append(dict(label=args.label, model=model, case=case, requests=len(values), request_bytes=bytes_,
                            p50_ms=round(float(np.percentile(values, 50)), 3), p95_ms=round(float(np.percentile(values, 95)), 3)))
    save_csv(out / "summary.csv", summary)
    meta = dict(label=args.label, tcp_nodelay=True, pings_ms=[round(p, 3) for p in pings], ping_p50_ms=float(np.median(pings)),
                cloud=cloud.health(), edge_threads=args.threads, requests=args.requests, warmup=args.warmup,
                start_index=args.start, seed=args.seed, random_weights=args.random_weights, argv=sys.argv)
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    for row in summary:
        print(row)


def run_policy(args):
    models, test, cloud = setup(args)
    if models.vit is None:
        raise SystemExit("Policy runs need --models vit or both")
    policy = parse_policy(args.policy)
    link, times = LinkEstimator(alpha=args.alpha), StageTimes(alpha=args.alpha)
    # Warm-up before the trace starts: fills the stage-time tables for every rung.
    for i, budget in enumerate([b for b in (49, 98, 147, 196) for _ in range(args.warmup)]):
        r = timed_request(cloud, models, "vit", str(budget), test.data[args.start - 1 - i], args.start - 1 - i)
        times.update(budget, r["edge_ms"], r["server_ms"])
    replayer = None
    (Path(args.output) / args.label).mkdir(parents=True, exist_ok=True)
    if args.trace:
        replayer = subprocess.Popen([sys.executable, args.replayer, "--trace", args.trace, "--iface", args.iface,
                                     "--delay-ms", str(args.delay_ms), "--log", str(Path(args.output) / args.label / f"{policy.name}_trace_applied.csv")])
        time.sleep(0.2)
    rows, t0, index = [], time.perf_counter(), args.start
    try:
        while time.perf_counter() - t0 < args.duration and index < len(test.targets):
            image, target = test.data[index], test.targets[index]
            t_start = time.perf_counter() - t0
            estimate = link.mbps
            budget = policy.choose(link, times)
            first = timed_request(cloud, models, "vit", str(budget), image, index)
            link.update(int(first["recv_bytes"]), first["recv_ms"], first["network_ms"], first["request_bytes"])
            times.update(budget, first["edge_ms"], first["server_ms"])
            final, escalated, total_ms, sent = first, False, first["total_ms"], first["request_bytes"]
            parts = {k: first[k] for k in ("edge_ms", "network_ms", "server_ms", "recv_ms")}
            if policy.escalate(budget, first["confidence"]):
                second = timed_request(cloud, models, "vit", "196", image, index)
                link.update(int(second["recv_bytes"]), second["recv_ms"], second["network_ms"], second["request_bytes"])
                times.update(196, second["edge_ms"], second["server_ms"])
                final, escalated = second, True
                total_ms += second["total_ms"]
                sent += second["request_bytes"]
                parts = {k: parts[k] + second[k] for k in parts}
            rows.append(dict(
                label=args.label, policy=policy.name, t_s=round(t_start, 3), image=index, target=target,
                budget=budget, escalated=int(escalated), request_bytes=sent, total_ms=round(total_ms, 3),
                first_total_ms=round(first["total_ms"], 3), first_confidence=round(first["confidence"], 5),
                final_confidence=round(final["confidence"], 5),
                correct=int(int(np.argmax(final["logits"])) == target),
                deadline_miss=int(total_ms > args.deadline_ms),  # one deadline for every policy, fixed ones included
                # Where the time went (summed over both requests when escalated):
                edge_ms=round(parts["edge_ms"], 3), network_ms=round(parts["network_ms"], 3),
                server_ms=round(parts["server_ms"], 3), recv_ms=round(parts["recv_ms"], 3),
                estimate_mbps_before=round(estimate, 3) if estimate is not None else "",
                base_ms=round(link.base_ms, 3) if link.base_ms is not None else "",
            ))
            index += 1
    finally:
        if replayer is not None:
            replayer.terminate()
            replayer.wait(timeout=10)
    out = Path(args.output) / args.label
    save_csv(out / f"{policy.name}.csv", rows)
    accuracy = float(np.mean([r["correct"] for r in rows]))
    summary = dict(label=args.label, policy=policy.name, images=len(rows), accuracy=round(accuracy, 4),
                   mean_bytes=round(float(np.mean([r["request_bytes"] for r in rows])), 1),
                   p50_ms=round(float(np.percentile([r["total_ms"] for r in rows], 50)), 3),
                   p95_ms=round(float(np.percentile([r["total_ms"] for r in rows], 95)), 3),
                   deadline_miss_rate=round(float(np.mean([r["deadline_miss"] for r in rows])), 4),
                   escalation_rate=round(float(np.mean([r["escalated"] for r in rows])), 4),
                   trace=args.trace, delay_ms=args.delay_ms, start_index=args.start, duration_s=args.duration,
                   alpha=args.alpha, deadline_ms=args.deadline_ms, random_weights=args.random_weights,
                   cloud=cloud.health())
    (out / f"{policy.name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description="SplitNet netem edge client")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("static", "policy"):
        p = sub.add_parser(name)
        p.add_argument("--host", default="cloud")
        p.add_argument("--port", type=int, default=8080)
        p.add_argument("--label", required=True)
        p.add_argument("--output", default="results/networking/static/cpu" if name == "static" else "results/networking/adaptive/cpu")
        p.add_argument("--data", default="data")
        p.add_argument("--threads", type=int, default=2, help="edge CPU threads (the edge always runs on CPU)")
        p.add_argument("--vgg-checkpoint", default="checkpoints/vgg11_bn.pt")
        p.add_argument("--vit-head", default="results/vit/accuracy_full/cifar10_head.pt")
        p.add_argument("--random-weights", action="store_true", help="smoke tests only")
    static = sub.choices["static"]
    static.add_argument("--models", choices=("vgg", "vit", "both"), default="both")
    static.add_argument("--requests", type=int, default=100)
    static.add_argument("--warmup", type=int, default=5)
    static.add_argument("--pings", type=int, default=20)
    static.add_argument("--start", type=int, default=2000, help="first TEST index")
    static.add_argument("--seed", type=int, default=909)
    policy = sub.choices["policy"]
    policy.add_argument("--models", choices=("vit", "both"), default="vit")
    policy.add_argument("--policy", required=True, help="fixed:98 | bandwidth:100 | escalate:100:0.62")
    policy.add_argument("--duration", type=float, default=80.0, help="seconds; match the trace length")
    policy.add_argument("--start", type=int, default=5000, help="first TEST index of the image stream")
    policy.add_argument("--warmup", type=int, default=3, help="requests per rung before the trace starts")
    policy.add_argument("--alpha", type=float, default=0.3, help="EWMA weight for estimates")
    policy.add_argument("--deadline-ms", type=float, default=100.0, help="deadline every policy is scored against")
    policy.add_argument("--trace", default=None)
    policy.add_argument("--replayer", default="src/splitnet/networking/testbed/replay_trace.py")
    policy.add_argument("--iface", default="eth0")
    policy.add_argument("--delay-ms", type=float, default=10.0, help="one-way delay kept while the rate changes")
    args = parser.parse_args()
    run_static(args) if args.command == "static" else run_policy(args)


if __name__ == "__main__":
    main()
