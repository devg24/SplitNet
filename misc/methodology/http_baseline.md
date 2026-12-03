# HTTP architecture and measurement protocol

## System architecture

The edge and cloud each load the same CIFAR-10 VGG11-BN checkpoint. The benchmark checks that their SHA256 hashes agree before sending images or activations. For split inference, the edge normalizes the input and runs through one of the five max-pooling layers. The cloud runs the remaining layers and returns ten logits per image. FP16 applies to transmitted activations. The cloud converts them to FP32 before inference. The clean HTTP benchmark experiment uses clean activations.

```mermaid
flowchart LR
    A["CIFAR-10 RGB image"] --> B["Edge normalizes and runs to the selected pool, 1 through 5"]
    B --> C["Encode FP32 or FP16 activation"]
    C -->|"HTTP POST /infer"| D["Cloud: validate shape and decode to FP32"]
    D --> E["Run remaining VGG11-BN layers"]
    E -->|"HTTP response: FP32 logits"| F["Edge: decode and score prediction"]
    A -->|"Raw upload control: uint8 RGB over HTTP"| G["Cloud: normalize and run full model"]
    G --> F
    A --> H["Local control: normalize and run full model on edge"]
```

## Implementation

The client uses a persistent HTTP connection and sends one request at a time to FastAPI. A request body starts with a four-byte big-endian length, followed by a compact JSON object with the inference mode, dtype, and NCHW tensor shape. The remaining bytes are a contiguous tensor in little-endian order. For raw image upload the tensor is uint8 RGB. For split inference it is an FP32 or FP16 activation. The server validates the shape and body size before decoding. Each response body contains 40 bytes of FP32 logits per image, with cloud decode, compute, and encode timings in HTTP headers.

The raw upload control sends uncompressed 32 × 32 RGB (3,072 tensor bytes per image) and normalizes on the cloud. The full-local control normalizes and runs the entire model on the edge. All three inference paths use identical normalization and checkpoint weights.

## Measurement protocol

1. **Correctness and utility.** Use CIFAR-10 test indices 0–256, in order, with batches of 16 and a final batch of one image. Compare all HTTP logits to local references at relative and absolute tolerances of 1e-5. For FP16, the reference includes the same cast to FP16 and restoration to FP32 before the cloud portion. Record top-1 accuracy and count prediction changes relative to both the precision-matched reference and the full local model. The 257-image result is a verification subset. The separate baseline evaluation covers all 10,000 test images.
2. **Latency.** Use 100 sequential single-image requests per case, with five warm-up requests excluded. Reuse the same test indices 0–99 for each case. Wall-clock latency starts with a uint8 image tensor in memory and ends with CPU logits available to the client. Exclude dataset loading and checkpoint initialization. Include preprocessing on whichever side performs it, model execution, serialization, the HTTP exchange, and any emulated delay. Synchronize CUDA during timed compute and decode stages when CUDA is selected.
3. **Bytes.** Record tensor payload, serialized request body, and response body separately. Subtract tensor bytes from request-body bytes to obtain request metadata overhead. Body counts exclude HTTP headers and transport framing. They measure application bytes and cannot be used as total wire traffic.
4. **Network profiles.** Run real HTTP over loopback and apply per-direction delays around the exchange. The delay is half the configured RTT plus body bits divided by configured bandwidth. This approximates propagation and body transfer time at a fixed rate. It omits packet-level effects such as congestion, loss, and jitter. The unshaped run measures the local HTTP path. The full-local control is measured once because it uses no HTTP connection.

| Profile | Added RTT | Body rate in each direction |
| --- | ---: | ---: |
| Unshaped loopback | 0 ms | No added transfer delay |
| LAN-like | 1 ms | 100 Mbps |
| Bandwidth-limited | 20 ms | 5 Mbps |
| High-latency | 80 ms | 100 Mbps |

The report records p50 and p95 for end-to-end time and each measured stage. HTTP exchange time includes server processing and sits inside end-to-end time. Adding it to the cloud stages would count them twice. Stage percentiles describe separate distributions, so they need not sum to the end-to-end percentile.

## Reproduce

Set up Python, the checkpoint, and CIFAR-10 using the [teammate guide](../guides/setup.md). From the repository root with the environment active:

```bash
python -m pip install -e ".[network]"
python -m splitnet.networking.http_server
```

In a second terminal with the same environment active, run the benchmark:

```bash
python -m splitnet.experiments.http_baseline --output results/tmp/http_baseline.json
```

The command writes a JSON summary and a matching `.requests.csv` with the individual observations. For a quick check, pass `--samples 17 --batch-size 8 --repeats 3 --warmup 1 --profile unshaped`. Stop the server with Ctrl+C when finished. For a two-machine run, start the server with `--host` set to the cloud machine's address on the team's private network and pass the same address to the client with `--host`. Use `--profile unshaped` to measure that link directly.

See the [clean HTTP benchmark results](../../results/networking/http_baseline/README.md), [benchmark JSON](../../results/networking/http_baseline/baseline.json), and [request log](../../results/networking/http_baseline/requests.csv).
