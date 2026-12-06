"""Build the bandwidth traces used by the policy runs (fixed before any run).

1. Synthetic step traces: the same four rates in two orders, 20 s each.
2. A real LTE uplink trace from the Mahimahi project (Netravali et al., USENIX
   ATC 2015), the emulator family Artic used. Mahimahi lists one timestamp (ms)
   per 1,500-byte delivery opportunity; we count them per second to get Mbit/s,
   floor at 0.1 Mbit/s (netem cannot set 0), and split the 141 s trace into a
   calibration segment (s 0-69) and a disjoint test segment (s 70-139).

    curl -LO https://raw.githubusercontent.com/ravinet/mahimahi/master/traces/Verizon-LTE-short.up
    python -m splitnet.networking.testbed.make_traces --mahimahi Verizon-LTE-short.up
"""
import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "traces"


def write(name, rates, step_s=1):
    (OUT / f"{name}.csv").write_text("t_s,mbps\n" + "".join(f"{step_s * i},{r:g}\n" for i, r in enumerate(rates)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mahimahi", default=None)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    write("step_calibration", (10, 2, 20, 5), step_s=20)
    write("step_test", (20, 5, 2, 10), step_s=20)
    if args.mahimahi:
        stamps = np.loadtxt(args.mahimahi, dtype=np.int64)
        per_second = np.bincount(stamps // 1000) * 1500 * 8 / 1e6
        mbps = np.maximum(np.round(per_second, 2), 0.1)
        write("lte_calibration", mbps[0:70])
        write("lte_test", mbps[70:140])
        print("calibration median", np.median(mbps[0:70]), "test median", np.median(mbps[70:140]))


if __name__ == "__main__":
    main()
