"""Run the SplitNet HTTP cloud endpoint with a pretrained CIFAR-10 checkpoint."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
import torch
import uvicorn

from splitnet.models.vgg import load_model
from splitnet.networking.transport import MAX_BODY_BYTES, MEDIA_TYPE, WIRE_DTYPES, decode_request, elapsed_ms, preprocess, sync
from splitnet.experiments.vgg_baseline import checksum


def create_app(checkpoint: Path, device: torch.device) -> FastAPI:
    model = load_model(checkpoint, device)
    app = FastAPI(title="SplitNet")
    metadata = {
        "checkpoint_sha256": checksum(checkpoint),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "fastapi": version("fastapi"),
        "uvicorn": version("uvicorn"),
    }

    @app.get("/health")
    def health():
        return metadata

    @torch.inference_mode()
    def run_inference(body: bytearray) -> Response:
        started = time.perf_counter()
        try:
            mode, tensor = decode_request(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        tensor = tensor.to(device)
        sync(device)
        decode_ms = elapsed_ms(started)

        started = time.perf_counter()
        logits = model(preprocess(tensor)) if mode == "raw" else model.cloud(tensor, mode)
        sync(device)
        compute_ms = elapsed_ms(started)

        started = time.perf_counter()
        response = logits.cpu().numpy().astype(WIRE_DTYPES["fp32"], copy=False).tobytes()
        encode_ms = elapsed_ms(started)
        return Response(
            response,
            media_type=MEDIA_TYPE,
            headers={
                "X-Cloud-Decode-Ms": f"{decode_ms:.6f}",
                "X-Cloud-Compute-Ms": f"{compute_ms:.6f}",
                "X-Cloud-Encode-Ms": f"{encode_ms:.6f}",
            },
        )

    @app.post("/infer")
    async def infer(request: Request):
        if request.headers.get("content-type") != MEDIA_TYPE:
            raise HTTPException(415, f"Expected {MEDIA_TYPE}")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                raise HTTPException(413, "Inference request is too large")
            body.extend(chunk)
        return await run_in_threadpool(run_inference, body)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vgg11_bn.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    app = create_app(args.checkpoint, torch.device(args.device))
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
