# Policy runs: settings and success criteria (fixed before any live run)

Written 2026-11-25, before any policy was run on a shaped link. Commit this file
before running `netem/run_policies.sh` on the test traces; do not edit it afterwards.

## Settings

| Setting | Value | How chosen |
| --- | --- | --- |
| Deadline D | 100 ms end to end | Fixed a priori as an interactive-response target; not tuned |
| Token ladder | 49 / 98 / 147 / 196 | All budgets in `splitnet.vit` |
| Escalation threshold | `THRESHOLD` = base-98 row of `results/vit/offline_policy/matched_bytes.csv` | Largest threshold whose TRAIN-validation mean bytes do not exceed fixed-147; TEST never used |
| Estimator smoothing | EWMA alpha 0.3; base latency = min over last 20 requests | Fixed a priori |
| Start rung (before any estimate) | 98 | Fixed a priori |
| Uplink | Trace replay, 10 ms one-way delay, 60-packet queue + BDP | `netem/replay_trace.py` |
| Downlink | 10 ms one-way delay, no rate limit (40-byte responses) | Fixed |
| Traces | `step_test` (80 s), `lte_test` (70 s, Mahimahi Verizon LTE uplink, s 70-139) | Built by `netem/make_traces.py` before any run; calibration segments are disjoint |
| Repeats | 3 per trace; image stream starts at TEST 5000 / 7000 / 9000; identical for every policy | Fixed |
| Policies | fixed-49, fixed-98, fixed-147, fixed-196, bandwidth-100ms, escalate-100ms-tTHRESHOLD | Fixed |

Calibration traces (`step_calibration`, `lte_calibration`) are only for a dry run that checks the
estimator tracks the applied rate. Nothing is tuned on them.

## Success criteria

- **H1, bandwidth adaptation:** on each test trace, bandwidth-100ms is not dominated by any fixed budget on
  (accuracy, deadline-miss rate), and it has a lower miss rate than fixed-196. Otherwise we report that
  adaptation did not help.
- **H2, confidence escalation:** escalate-100ms has higher accuracy than bandwidth-100ms on each test trace.
  Its added bytes, latency and miss rate are reported as the cost, whatever they are.
- **H3, offline (no network):** at matched mean bytes, escalation from 98 tokens has higher TEST accuracy than
  fixed-147, with a paired 95% interval above zero.

All three are reported whether or not they hold. Per-image rows are kept for every run.

## Amendment, 2026-11-25, written before any T4-cloud run

- **Primary configuration: T4 cloud.** The deployment cloud is a GPU, and the team decided before the
  CPU-cloud test runs finished that main results use the T4 where hardware changes findings. The T4 measured
  2.2-2.4 ms of ViT cloud compute per request vs ~15-31 ms on the testbed's CPU (`results/compute/t4_cloud_compute.csv`).
  T4-cloud runs (`CLOUD=t4 sh netem/run_policies.sh`, results in `results/netem/policy_t4/`) use the same
  link, traces, repeats, image streams, policies, deadline, threshold and smoothing as above. The only change:
  the cloud answers after the T4's median compute time for the case, with the same model's precomputed logits
  (live CPU runs matched them on all 22,502 images). The edge still computes on the testbed CPU.
- **H1 and H2 are evaluated exactly as above** on the T4-cloud runs. The CPU-cloud runs in
  `results/netem/policy/` are reported as a secondary configuration showing hardware sensitivity.
- **Scoring fix (before the CPU-cloud test runs):** every policy, fixed ones included, is scored against
  the same 100 ms deadline (`--deadline-ms`). The calibration dry run had not counted misses for fixed policies.

## Amendment 2, 2026-11-25, before any complete T4-cloud run

The first T4-cloud attempt was stopped after one policy (fixed-49, step_test r1) and its partial results were
deleted, for two protocol improvements that apply to all T4-cloud runs:

- Every per-image row now records edge, network, server and body-arrival milliseconds, so deadline misses can
  be attributed to the edge machine or to the link. In the stopped attempt the fastest requests were
  11-14 ms faster than the CPU-cloud run (the expected T4 saving) but median edge time was higher, from load on
  the MacBook running the edge.
- Policy order is shuffled per trace and repeat (seeded by trace name and repeat number) so drift in the edge
  machine's speed does not always fall on the same policies.

Settings, hypotheses and scoring are otherwise unchanged. The MacBook is kept plugged in and otherwise idle.
