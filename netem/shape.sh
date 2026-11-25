#!/bin/sh
# Shape this container's eth0 egress.  Usage:
#   shape.sh off
#   shape.sh <one_way_delay_ms> <rate_mbit|none> [loss_pct] [queue_pkts]
# netem's limit counts packets in the delay line too, so the limit is the
# bottleneck queue (default 60 packets, as in Artic) plus the bandwidth-delay
# product; otherwise long-delay profiles drop packets without congestion.
set -e
IF=${IFACE:-eth0}
if [ "$1" = "off" ]; then tc qdisc del dev "$IF" root 2>/dev/null || true; tc qdisc show dev "$IF"; exit 0; fi
DELAY=$1; RATE=$2; LOSS=${3:-0}; QUEUE=${4:-60}
if [ "$RATE" = "none" ]; then
  LIMIT=1000; ARGS="delay ${DELAY}ms"
else
  BDP=$(awk -v r="$RATE" -v d="$DELAY" 'BEGIN { printf "%d", (r * 1e6 / 8) * (d / 1000) / 1500 + 1 }')
  LIMIT=$((QUEUE + BDP)); ARGS="delay ${DELAY}ms rate ${RATE}mbit"
fi
[ "$LOSS" != "0" ] && ARGS="$ARGS loss ${LOSS}%"
tc qdisc replace dev "$IF" root netem $ARGS limit $LIMIT
tc qdisc show dev "$IF"
