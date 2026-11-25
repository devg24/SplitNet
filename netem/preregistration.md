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
