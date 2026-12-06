"""Replay a bandwidth trace on one interface with tc netem (edge container).

Trace CSV: ``t_s,mbps`` rows, one per step (any step length). The rate set
at t_s holds until the next row; the last row holds until the replayer is
stopped. Delay and the 60-packet bottleneck queue stay fixed. Standard library only.

    python -m splitnet.networking.testbed.replay_trace --trace src/splitnet/networking/testbed/traces/step_test.csv --delay-ms 10
"""
import argparse
import csv
import subprocess
import time


def apply(iface, delay_ms, mbps, queue, loss):
    # Same rule as shape.sh: bottleneck queue plus the bandwidth-delay product.
    limit = queue + int(mbps * 1e6 / 8 * delay_ms / 1000 / 1500) + 1
    command = ["tc", "qdisc", "replace", "dev", iface, "root", "netem", "delay", f"{delay_ms}ms",
               "rate", f"{mbps}mbit", "limit", str(limit)]
    if loss > 0:
        command += ["loss", f"{loss}%"]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True)
    parser.add_argument("--iface", default="eth0")
    parser.add_argument("--delay-ms", type=float, default=10.0)
    parser.add_argument("--queue", type=int, default=60, help="bottleneck queue in packets (drop-tail)")
    parser.add_argument("--loss", type=float, default=0.0)
    parser.add_argument("--log", default=None, help="CSV of when each rate was actually applied")
    args = parser.parse_args()
    with open(args.trace) as file:
        steps = [(float(r["t_s"]), float(r["mbps"])) for r in csv.DictReader(file)]
    applied, t0 = [], time.monotonic()
    try:
        for t_s, mbps in steps:
            wait = t0 + t_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            apply(args.iface, args.delay_ms, mbps, args.queue, args.loss)
            applied.append((round(time.monotonic() - t0, 3), mbps))
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        if args.log:
            with open(args.log, "w") as file:
                file.write("t_s,mbps\n" + "".join(f"{t},{m}\n" for t, m in applied))


if __name__ == "__main__":
    import signal

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    main()
