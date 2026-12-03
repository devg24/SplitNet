"""Pool the live policy runs per trace and test the preregistered criteria.

    python -m splitnet.analysis.policy_summary            # results/networking/adaptive/cpu/summary.csv

Pools the repeats of each test trace, reports accuracy and deadline-miss rate
with Wilson 95% intervals, mean bytes, median latency and the budget mix, and
evaluates H1/H2 from misc/methodology/network_preregistration.md. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

POLICIES = ("fixed-49", "fixed-98", "fixed-147", "fixed-196", "bandwidth-100ms", "escalate-100ms-t0.835")


def wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def time_weighted_miss(data, step_s: float = 0.05):
    """Secondary metric (not preregistered): share of the run's time during which the request in
    flight would miss the deadline. The per-image rate under-weights slow stretches for policies
    that send large payloads, because they complete few images there; this weights time instead."""
    hits = total = 0
    for run in data:
        spans = [(float(r["t_s"]), float(r["t_s"]) + float(r["total_ms"]) / 1000, int(r["deadline_miss"])) for r in run]
        i, t, end = 0, 0.0, spans[-1][1]
        while t < end:
            while i < len(spans) - 1 and spans[i][1] <= t:
                i += 1
            start, stop, miss = spans[i]
            if start <= t < stop:
                total += 1
                hits += miss
            t += step_s
    return 100 * hits / total if total else float("nan")


def summarize(root: Path, trace: str, repeats: int, policies=POLICIES):
    rows = []
    for policy in policies:
        data, runs = [], []
        for r in range(1, repeats + 1):
            path = root / f"{trace}_r{r}" / f"{policy}.csv"
            if path.exists():
                runs.append(list(csv.DictReader(path.open())))
                data += runs[-1]
        if not data:
            continue
        n = len(data)
        correct = sum(int(d["correct"]) for d in data)
        miss = sum(int(d["deadline_miss"]) for d in data)
        acc_lo, acc_hi = wilson(correct, n)
        miss_lo, miss_hi = wilson(miss, n)
        mix = {}
        for d in data:
            mix[d["budget"]] = mix.get(d["budget"], 0) + 1
        rows.append(dict(
            trace=trace, policy=policy, images=n,
            accuracy_pct=round(100 * correct / n, 2), accuracy_ci_low=round(acc_lo, 2), accuracy_ci_high=round(acc_hi, 2),
            miss_pct=round(100 * miss / n, 2), miss_ci_low=round(miss_lo, 2), miss_ci_high=round(miss_hi, 2),
            time_miss_pct_secondary=round(time_weighted_miss(runs), 2),
            mean_kb=round(statistics.mean(float(d["request_bytes"]) for d in data) / 1000, 2),
            p50_ms=round(statistics.median(float(d["total_ms"]) for d in data), 1),
            escalation_pct=round(100 * statistics.mean(int(d["escalated"]) for d in data), 1),
            budget_mix=" ".join(f"{b}:{100 * c / n:.0f}%" for b, c in sorted(mix.items(), key=lambda x: int(x[0]))),
        ))
    return rows


def criteria(rows):
    by = {r["policy"]: r for r in rows}
    bw, esc = by["bandwidth-100ms"], by["escalate-100ms-t0.835"]
    fixed = [r for r in rows if r["policy"].startswith("fixed")]
    dominated_by = [f["policy"] for f in fixed
                    if f["accuracy_pct"] >= bw["accuracy_pct"] and f["miss_pct"] <= bw["miss_pct"]
                    and (f["accuracy_pct"] > bw["accuracy_pct"] or f["miss_pct"] < bw["miss_pct"])]
    return dict(
        H1_not_dominated=not dominated_by, H1_dominated_by=dominated_by,
        H1_fewer_misses_than_fixed196=bw["miss_pct"] < by["fixed-196"]["miss_pct"],
        H1_holds=(not dominated_by) and bw["miss_pct"] < by["fixed-196"]["miss_pct"],
        H2_escalate_more_accurate=esc["accuracy_pct"] > bw["accuracy_pct"],
        note="Point estimates, as preregistered; see the intervals before reading small differences as real.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="results/networking/adaptive/cpu")
    parser.add_argument("--traces", nargs="+", default=["step_test", "lte_test"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = Path(args.root)
    rows, verdicts = [], {}
    for trace in args.traces:
        trace_rows = summarize(root, trace, args.repeats)
        rows += trace_rows
        verdicts[trace] = criteria(trace_rows)
    with (root / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "criteria.json").write_text(json.dumps(verdicts, indent=2) + "\n")
    for row in rows:
        print(row)
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
