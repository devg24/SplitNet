"""Static-profile latency with the cloud compute measured on the T4.

The static runs are open loop (no request depends on an earlier one), so each
request's measured CPU cloud compute can be swapped for the T4's median for
that case while its real edge and network times are kept:

    t4_total = total - compute_cpu + compute_t4

(``server_ms - compute_ms`` = decode/encode overhead stays measured.) Full-local
cases never touch the cloud and are unchanged. Writes per-case p50/p95 for both
clouds and, per profile and model, whether the fastest case or the case ranking
changes.

    python -m splitnet.analysis.static_t4      # results/networking/static/t4_estimate/
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def percentile(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--static", default="results/networking/static/cpu")
    parser.add_argument("--t4", default="results/compute/t4_cloud_compute.csv")
    parser.add_argument("--output", default="results/networking/static/t4_estimate")
    args = parser.parse_args()
    with open(args.t4) as file:
        t4 = {(r["model"], r["case"]): float(r["p50_ms"]) for r in csv.DictReader(file)}

    summary, rankings = [], {}
    for profile_dir in sorted(p for p in Path(args.static).iterdir() if (p / "requests.csv").exists()):
        rows = list(csv.DictReader((profile_dir / "requests.csv").open()))
        cases = list(dict.fromkeys((r["model"], r["case"]) for r in rows))
        for model, case in cases:
            subset = [r for r in rows if r["model"] == model and r["case"] == case]
            cpu = [float(r["total_ms"]) for r in subset]
            if case == "local":
                t4_totals = cpu
            else:
                t4_totals = [float(r["total_ms"]) - float(r["compute_ms"]) + t4[(model, case)] for r in subset]
            summary.append(dict(
                profile=profile_dir.name, model=model, case=case, requests=len(subset),
                network_p50_ms=round(statistics.median(float(r["network_ms"]) for r in subset), 2),
                cpu_cloud_compute_p50_ms=round(statistics.median(float(r["compute_ms"]) for r in subset), 2),
                t4_cloud_compute_ms="" if case == "local" else t4[(model, case)],
                cpu_cloud_p50_ms=round(percentile(cpu, 0.5), 2), cpu_cloud_p95_ms=round(percentile(cpu, 0.95), 2),
                t4_cloud_p50_ms=round(percentile(t4_totals, 0.5), 2), t4_cloud_p95_ms=round(percentile(t4_totals, 0.95), 2),
            ))
        for model in dict.fromkeys(m for m, _ in cases):
            entries = [s for s in summary if s["profile"] == profile_dir.name and s["model"] == model]
            networked = [e for e in entries if e["case"] != "local"]
            cpu_order = [e["case"] for e in sorted(networked, key=lambda e: e["cpu_cloud_p50_ms"])]
            t4_order = [e["case"] for e in sorted(networked, key=lambda e: e["t4_cloud_p50_ms"])]
            all_cpu = min(entries, key=lambda e: e["cpu_cloud_p50_ms"])["case"]
            all_t4 = min(entries, key=lambda e: e["t4_cloud_p50_ms"])["case"]
            rankings[f"{profile_dir.name}/{model}"] = dict(
                fastest_networked_cpu=cpu_order[0], fastest_networked_t4=t4_order[0],
                fastest_overall_cpu=all_cpu, fastest_overall_t4=all_t4,
                networked_order_cpu=cpu_order, networked_order_t4=t4_order,
                order_changed=cpu_order != t4_order,
            )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    (out / "rankings.json").write_text(json.dumps(dict(
        method="t4_total = measured total - measured CPU cloud compute + T4 median compute; local cases unchanged",
        t4_source=args.t4, rankings=rankings), indent=2) + "\n")
    for key, value in rankings.items():
        print(key, "fastest overall CPU/T4:", value["fastest_overall_cpu"], "/", value["fastest_overall_t4"],
              "| networked order changed:", value["order_changed"])


if __name__ == "__main__":
    main()
