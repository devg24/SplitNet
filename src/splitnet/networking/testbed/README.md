# Network emulation testbed (Tiers 1-2)

Two Docker containers on one bridge network: `edge` (client) and `cloud` (server). `tc netem` on each
container's `eth0` shapes that direction of the link, so every latency is measured on real packets. No
application code sleeps. The earlier clean HTTP benchmark and ViT timing runs used application-level delays and are
superseded by these runs.

## One-time setup (MacBook)

1. Docker Desktop with at least 4 CPUs and 6 GB of memory (Settings > Resources). Each container is capped at 2 CPUs.
2. The DeiT weights must already be in `~/.cache/huggingface` (running `python -m splitnet.experiments.vit_accuracy` once
   downloads them). Containers mount that folder read-only and never download.
3. `results/vit/accuracy_full/cifar10_head.pt` must exist (written by `vit_accuracy`), plus `checkpoints/vgg11_bn.pt`
   and `data/cifar-10-batches-py/`.

## Smoke test first (about 5 minutes including the image build)

```bash
docker compose -f src/splitnet/networking/testbed/docker-compose.yml up -d --build
docker compose -f src/splitnet/networking/testbed/docker-compose.yml exec edge sh src/splitnet/networking/testbed/shape.sh 10 5 0     # must print a netem qdisc
REQUESTS=10 sh src/splitnet/networking/testbed/run_static.sh unshaped bandwidth_limited
```

If `shape.sh` fails with "Specified qdisc not found" or "Operation not permitted", netem is unavailable in this
Docker VM: try OrbStack, or a Linux VM (UTM or Multipass) with Docker installed.

## Static profiles

```bash
sh src/splitnet/networking/testbed/run_static.sh        # 6 profiles x 18 cases x 100 requests, about 30-40 minutes
```

Writes `results/networking/static/cpu/<profile>/` with `requests.csv` (every request), `summary.csv` (p50/p95),
`run.json`, `ping.txt` and `iperf3.json`. Check `ping.txt` and `iperf3.json` against the intended RTT and rate
before using a profile's numbers.

| Profile | One-way delay | Rate (both directions) | Uplink loss |
| --- | --- | --- | --- |
| unshaped | none | none | 0 |
| lan_like | 0.5 ms | 100 Mbit/s | 0 |
| bandwidth_limited | 10 ms | 5 Mbit/s | 0 |
| high_latency | 40 ms | 100 Mbit/s | 0 |
| bandwidth_limited_loss1 / _loss3 | 10 ms | 5 Mbit/s | 1% / 3% |

## Policy runs on bandwidth traces

1. Offline threshold (TRAIN validation only): `python -m splitnet.experiments.vit_accuracy --split train`, then
   `python -m splitnet.experiments.vit_offline_policy`. Take the base-98 `threshold` from `results/vit/offline_policy/matched_bytes.csv`.
2. Dry run on the calibration traces:
   `THRESHOLD=<value> TRACES="step_calibration lte_calibration" REPEATS=1 sh src/splitnet/networking/testbed/run_policies.sh`.
   Check that `estimate_mbps_before` in the per-image CSVs follows the applied rates in `*_trace_applied.csv`.
3. Commit `misc/methodology/network_preregistration.md`, then the real runs: `THRESHOLD=<value> sh src/splitnet/networking/testbed/run_policies.sh`
   (2 traces x 3 repeats x 6 policies, about 50 minutes).

Writes `results/networking/adaptive/cpu/<trace>_r<repeat>/<policy>.csv` (one row per image),
`<policy>_summary.json` and `<policy>_trace_applied.csv`.

## Traces

`src/splitnet/networking/testbed/traces/` holds per-second rates. `step_*` are synthetic; `lte_*` come from Mahimahi's
`Verizon-LTE-short.up` (Netravali et al., USENIX ATC 2015). Rebuild with `src/splitnet/networking/testbed/make_traces.py`.

## Known limits

- Edge and cloud share one laptop's CPU (2 cores each). Compute times are not those of a phone or a server.
- One request is in flight at a time, with no cross traffic. Loss and queueing come from netem, not a real
  cellular link.
- The bandwidth estimate falls back to a lower bound when a whole body arrives in one read (fast links).
