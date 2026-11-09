# Week 2 HTTP benchmark results

Rerun on November 9, 2026 at all five max-pooling splits on one macOS arm64 laptop. The edge and cloud ran in separate CPU processes over loopback. The three emulated profiles add configured delays around real HTTP requests. The checkpoint hash, package versions, and thread settings are in the benchmark JSON.

## Correctness and HTTP body sizes

Full local accuracy was **92.61% (238/257)** on the verification subset. All ten split/precision cases and raw upload matched the predictions of their precision-matched local references. Verification used batches of 16 with a final batch of one image. Per-case logit differences are in the JSON.

| Case | Subset accuracy | Prediction changes vs. full local | Tensor bytes/image | Request body bytes/image | Response body bytes/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw RGB upload | 92.61% | 0 | 3,072 | 3,126 | 40 |
| Pool 1 FP32 | 92.61% | 0 | 65,536 | 65,592 | 40 |
| Pool 1 FP16 | 92.61% | 0 | 32,768 | 32,824 | 40 |
| Pool 2 FP32 | 92.61% | 0 | 32,768 | 32,823 | 40 |
| Pool 2 FP16 | 92.61% | 0 | 16,384 | 16,439 | 40 |
| Pool 3 FP32 | 92.61% | 0 | 16,384 | 16,439 | 40 |
| Pool 3 FP16 | 92.61% | 0 | 8,192 | 8,247 | 40 |
| Pool 4 FP32 | 92.61% | 0 | 8,192 | 8,247 | 40 |
| Pool 4 FP16 | 92.61% | 0 | 4,096 | 4,151 | 40 |
| Pool 5 FP32 | 92.61% | 0 | 2,048 | 2,103 | 40 |
| Pool 5 FP16 | 92.61% | 0 | 1,024 | 1,079 | 40 |
| Full local | 92.61% | 0 | 0 | 0 | 0 |

Pool 5 FP16 used **1,079 request-body bytes per image** versus **3,126** for raw RGB upload, a **65.5% reduction**. Pools 1 through 4 produced larger bodies than raw RGB at either precision. Body counts include request metadata and exclude HTTP headers and lower-layer framing.

## End-to-end latency

Cells show **p50 / p95 in milliseconds** across 100 single-image observations per case after five warm-up requests. The full-local control uses the same input indices and is measured once. The log contains 4,500 measured runs across 45 cases.

| Case | Unshaped loopback | LAN-like (100 Mbps, 1 ms added RTT) | Bandwidth-limited (5 Mbps, 20 ms) | High-latency (100 Mbps, 80 ms) |
| --- | ---: | ---: | ---: | ---: |
| Raw RGB upload | 7.51 / 8.11 | 9.64 / 12.25 | 42.16 / 46.39 | 113.26 / 116.74 |
| Pool 1 FP32 | 7.85 / 8.31 | 16.15 / 16.82 | 156.56 / 158.73 | 119.12 / 122.24 |
| Pool 1 FP16 | 7.52 / 8.03 | 12.76 / 13.62 | 103.72 / 106.83 | 116.18 / 118.48 |
| Pool 2 FP32 | 7.86 / 8.45 | 12.80 / 13.43 | 104.62 / 106.71 | 117.35 / 121.22 |
| Pool 2 FP16 | 7.73 / 8.55 | 10.91 / 11.40 | 73.29 / 77.24 | 107.36 / 117.54 |
| Pool 3 FP32 | 7.69 / 8.17 | 10.94 / 11.51 | 70.39 / 77.58 | 101.05 / 112.66 |
| Pool 3 FP16 | 7.64 / 8.13 | 10.25 / 11.06 | 55.06 / 60.48 | 115.00 / 119.29 |
| Pool 4 FP32 | 7.85 / 8.34 | 10.59 / 11.10 | 54.91 / 59.70 | 117.78 / 122.28 |
| Pool 4 FP16 | 7.81 / 8.26 | 10.26 / 30.21 | 46.35 / 51.66 | 117.81 / 123.00 |
| Pool 5 FP32 | 8.18 / 9.46 | 10.00 / 16.73 | 40.99 / 46.58 | 118.31 / 122.31 |
| Pool 5 FP16 | 8.46 / 9.82 | 9.19 / 9.76 | 38.29 / 40.84 | 117.78 / 122.87 |
| Full local | 7.44 / 10.91 | — | — | — |

On the emulated bandwidth-limited profile, the median latency for Pool 2 fell from **104.62 ms** in FP32 to **73.29 ms** in FP16. Pool 4 went from **54.91 ms** to **46.35 ms**. These measurements reflect one laptop and application-level network emulation.

See the [benchmark JSON](week2_baseline.json) for per-stage percentiles, the [request CSV](week2_baseline.requests.csv) for individual measurements, and the [methodology and run commands](../report/week2-methodology.md).
