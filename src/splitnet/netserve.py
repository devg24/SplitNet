"""Cloud server for the netem testbed (runs in the ``cloud`` container).

    python -m splitnet.netserve --models both --host 0.0.0.0 --port 8080

POST /infer with headers ``X-Model`` (vgg|vit) and ``X-Case`` and the wire
bytes as the body. The response body is ten FP32 logits (40 bytes). Headers:

  X-Confidence   max softmax probability (the model's own confidence)
  X-Compute-Ms   cloud model time
  X-Server-Ms    decode + compute + encode, from full body to response
  X-Recv-Ms      time from the first body chunk to the last
  X-Recv-Bytes   bytes that arrived after the first chunk

X-Recv-Bytes / X-Recv-Ms is a direct sample of uplink throughput under the
shaped link: the edge estimates bandwidth from it without being told the
profile. Inference is serialized (one request at a time).

GET /ping returns an empty 204 (RTT probe). GET /health returns versions.
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from splitnet.netcases import cloud_infer, load_models

MAX_BODY = 200_000


def make_handler(models, lock: threading.Lock, metadata: dict):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: one connection for a whole run

        def setup(self):
            super().setup()
            # Response headers and body are separate writes; avoid Nagle/delayed-ACK stalls.
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *args):
            pass

        def _reply(self, status: int, body: bytes = b"", headers: dict | None = None):
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            if self.path == "/ping":
                self._reply(204)
            elif self.path == "/health":
                self._reply(200, json.dumps(metadata).encode(), {"Content-Type": "application/json"})
            else:
                self._reply(404)

        def do_POST(self):
            if self.path != "/infer":
                self._reply(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                model, case = self.headers["X-Model"], self.headers["X-Case"]
            except (TypeError, ValueError, KeyError):
                self._reply(400)
                return
            if not 0 < length <= MAX_BODY:
                self._reply(400)
                return
            # Time the body's arrival: first chunk, then the rest.
            first = self.rfile.read1(length)
            t_first = time.perf_counter()
            chunks, received = [first], len(first)
            while received < length:
                chunk = self.rfile.read(length - received)
                if not chunk:
                    self._reply(400)
                    return
                chunks.append(chunk)
                received += len(chunk)
            t_last = time.perf_counter()
            body = b"".join(chunks)
            started = time.perf_counter()
            try:
                with lock:
                    logits, compute_ms = cloud_infer(models, model, case, body)
            except ValueError as error:
                self._reply(400, str(error).encode())
                return
            confidence = float(torch.softmax(logits, dim=-1).max())
            payload = logits.numpy().astype("<f4").tobytes()
            self._reply(200, payload, {
                "Content-Type": "application/octet-stream",
                "X-Confidence": f"{confidence:.6f}",
                "X-Compute-Ms": f"{compute_ms:.3f}",
                "X-Server-Ms": f"{(time.perf_counter() - started) * 1000:.3f}",
                "X-Recv-Ms": f"{(t_last - t_first) * 1000:.3f}",
                "X-Recv-Bytes": str(length - len(first)),
            })

    return Handler


def main():
    parser = argparse.ArgumentParser(description="SplitNet netem cloud server")
    parser.add_argument("--models", choices=("vgg", "vit", "both"), default="both")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    parser.add_argument("--device", default="cpu", help="cloud device: cpu or cuda (T4)")
    parser.add_argument("--vgg-checkpoint", default="checkpoints/vgg11_bn.pt")
    parser.add_argument("--vit-head", default="results/vit/accuracy_full/cifar10_head.pt")
    parser.add_argument("--random-weights", action="store_true", help="smoke tests only")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    models = load_models(args.models, args.vgg_checkpoint, args.vit_head, device=args.device, random_weights=args.random_weights)
    metadata = dict(
        role="cloud", tcp_nodelay=True, models=args.models, threads=args.threads, device=args.device,
        device_name=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.machine(), random_weights=args.random_weights,
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, machine=platform.machine(),
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(models, threading.Lock(), metadata))
    print(f"SplitNet cloud on {args.host}:{args.port} ({args.models})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
