# Week 2 HTTP benchmark results

Measured November 9, 2026 on one macOS arm64 laptop, with the edge and cloud in separate CPU processes over loopback. The three link profiles apply configured delays around real HTTP requests. The checkpoint SHA256, package versions, and thread settings are recorded in the benchmark JSON.

## Correctness and HTTP body sizes

Full local accuracy was **92.61% (238/257)** on the verification subset. All six split/precision cases and raw upload matched the predictions of their precision-matched local references. The largest absolute logit difference is recorded per case in the JSON. Verification used batches of 16 with a final batch of one image.

| Case | Subset accuracy | Prediction changes vs. full local | Tensor bytes/image | Request body bytes/image | Response body bytes/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw RGB upload | 92.61% | 0 | 3,072 | 3,126 | 40 |
| Pool 1 FP32 | 92.61% | 0 | 65,536 | 65,592 | 40 |
| Pool 1 FP16 | 92.61% | 0 | 32,768 | 32,824 | 40 |
| Pool 3 FP32 | 92.61% | 0 | 16,384 | 16,439 | 40 |
| Pool 3 FP16 | 92.61% | 0 | 8,192 | 8,247 | 40 |
| Pool 5 FP32 | 92.61% | 0 | 2,048 | 2,103 | 40 |
| Pool 5 FP16 | 92.61% | 0 | 1,024 | 1,079 | 40 |
| Full local | 92.61% | 0 | 0 | 0 | 0 |

Pool 5 FP16 used **1,079 request-body bytes per image** versus **3,126** for raw RGB upload, a **65.5% reduction**. Pool 1 and Pool 3 requests were larger than raw RGB at either precision. Body counts include request metadata and exclude HTTP headers and lower-layer framing.

## End-to-end latency

Cells report **p50 / p95 in milliseconds** over 100 single-image observations per case, after five warm-up requests. The full-local control uses the same input indices and is measured once.

| Case | Unshaped loopback | LAN-like (100 Mbps, 1 ms added RTT) | Bandwidth-limited (5 Mbps, 20 ms) | High-latency (100 Mbps, 80 ms) |
| --- | ---: | ---: | ---: | ---: |
| Raw RGB upload | 7.56 / 8.13 | 9.15 / 9.66 | 40.06 / 43.44 | 102.65 / 111.63 |
| Pool 1 FP32 | 7.87 / 8.32 | 15.85 / 16.35 | 149.93 / 156.52 | 114.06 / 117.47 |
| Pool 1 FP16 | 7.72 / 8.29 | 12.48 / 12.88 | 97.89 / 100.72 | 111.07 / 115.60 |
| Pool 3 FP32 | 7.71 / 8.17 | 10.76 / 11.33 | 66.77 / 72.63 | 108.66 / 115.51 |
| Pool 3 FP16 | 7.71 / 8.27 | 10.29 / 10.95 | 51.38 / 57.19 | 108.84 / 114.89 |
| Pool 5 FP32 | 7.85 / 8.34 | 9.71 / 10.17 | 38.38 / 41.58 | 108.28 / 114.46 |
| Pool 5 FP16 | 7.86 / 8.36 | 10.06 / 10.82 | 36.35 / 38.76 | 108.79 / 116.16 |
| Full local | 6.68 / 7.06 | — | — | — |

Under the bandwidth-limited profile, Pool 5 FP16 reached a p50 of **36.35 ms** versus **40.06 ms** for raw upload. Actual results on separate machines depend on their compute speeds and network behavior. These measurements characterize one laptop and application-level emulation.

See the [benchmark JSON](week2_baseline.json) for per-stage percentiles, the [request CSV](week2_baseline.requests.csv) for all observations, and the [methodology and run commands](../report/week2-methodology.md).
