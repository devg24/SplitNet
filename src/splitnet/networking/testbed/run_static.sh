#!/bin/sh
# Static link profiles (Tier 1). Run from the repo root on the host:
#   sh src/splitnet/networking/testbed/run_static.sh            # all profiles, 100 requests per case
#   REQUESTS=10 sh src/splitnet/networking/testbed/run_static.sh unshaped bandwidth_limited   # quick check
# Same rates and RTTs as the clean HTTP benchmark profiles, now as real packets, plus loss.
set -e
DC="docker compose -f src/splitnet/networking/testbed/docker-compose.yml"
REQUESTS=${REQUESTS:-100}
OUT=results/networking/static/cpu
PROFILES=${*:-"unshaped lan_like bandwidth_limited high_latency bandwidth_limited_loss1 bandwidth_limited_loss3"}

shape_both() {  # one-way delay, rate, uplink loss
  $DC exec -T edge sh src/splitnet/networking/testbed/shape.sh "$1" "$2" "$3"
  $DC exec -T cloud sh src/splitnet/networking/testbed/shape.sh "$1" "$2" 0
}

$DC up -d --build
until $DC exec -T edge python -c "import http.client as h; c=h.HTTPConnection('cloud',8080,timeout=2); c.request('GET','/ping'); c.getresponse()" 2>/dev/null; do
  echo "waiting for cloud..."; sleep 3
done
$DC exec -d cloud iperf3 -s >/dev/null 2>&1 || true

for P in $PROFILES; do
  case $P in
    unshaped)                $DC exec -T edge sh src/splitnet/networking/testbed/shape.sh off; $DC exec -T cloud sh src/splitnet/networking/testbed/shape.sh off ;;
    lan_like)                shape_both 0.5 100 0 ;;
    bandwidth_limited)       shape_both 10 5 0 ;;
    high_latency)            shape_both 40 100 0 ;;
    bandwidth_limited_loss1) shape_both 10 5 1 ;;
    bandwidth_limited_loss3) shape_both 10 5 3 ;;
    *) echo "unknown profile $P"; exit 1 ;;
  esac
  mkdir -p $OUT/$P
  # Validate the emulator before measuring: RTT, throughput, and the qdisc actually installed.
  $DC exec -T edge sh -c "tc qdisc show dev eth0; ping -c 20 -i 0.2 cloud" > $OUT/$P/ping.txt
  $DC exec -T edge iperf3 -c cloud -t 5 -J > $OUT/$P/iperf3.json || echo "iperf3 failed for $P"
  $DC exec -T edge python -m splitnet.networking.benchmark static --label $P --models both --requests $REQUESTS
done
$DC exec -T edge sh src/splitnet/networking/testbed/shape.sh off; $DC exec -T cloud sh src/splitnet/networking/testbed/shape.sh off
echo "Done: $OUT"
