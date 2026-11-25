#!/bin/sh
# Live policy runs on bandwidth traces (Tier 2). Run from the repo root on the host,
# after netem/preregistration.md is filled in and committed:
#   sh netem/run_policies.sh                 # test traces, 3 repeats
#   TRACES="step_calibration lte_calibration" REPEATS=1 sh netem/run_policies.sh   # dry run
#   CLOUD=t4 THRESHOLD=0.835 sh netem/run_policies.sh   # T4-cloud runs -> results/netem/policy_t4
set -e
DC="docker compose -f netem/docker-compose.yml"
TRACES=${TRACES:-"step_test lte_test"}
REPEATS=${REPEATS:-3}
DEADLINE=${DEADLINE:-100}
THRESHOLD=${THRESHOLD:?set THRESHOLD from results/vit/offline_policy/matched_bytes.csv (base 98)}
POLICIES=${POLICIES:-"fixed:49 fixed:98 fixed:147 fixed:196 bandwidth:$DEADLINE escalate:$DEADLINE:$THRESHOLD"}
# CLOUD=cpu: the cloud container computes on its CPU.  CLOUD=t4: same real link, but the cloud
# answers after the T4's measured compute time (see splitnet.netserve, "T4 replay").
CLOUD=${CLOUD:-cpu}
if [ "$CLOUD" = "t4" ]; then
  for f in results/vit/accuracy_full/test_predictions.npz results/compute/t4_cloud_compute.csv; do
    [ -f "$f" ] || { echo "Missing $f"; exit 1; }
  done
  export CLOUD_EXTRA="--replay-logits results/vit/accuracy_full/test_predictions.npz --replay-compute results/compute/t4_cloud_compute.csv"
  OUT=results/netem/policy_t4
else
  export CLOUD_EXTRA=""
  OUT=results/netem/policy
fi

$DC up -d --build --force-recreate
until $DC exec -T edge python -c "import http.client as h; c=h.HTTPConnection('cloud',8080,timeout=2); c.request('GET','/ping'); c.getresponse()" 2>/dev/null; do
  echo "waiting for cloud..."; sleep 3
done
# Downlink: 10 ms one-way, no rate limit (responses are 40 bytes). Uplink: the replayer.
$DC exec -T cloud sh netem/shape.sh 10 none 0

for T in $TRACES; do
  LEN=$(($(wc -l < netem/traces/$T.csv) - 1)); STEP=$(sed -n 3p netem/traces/$T.csv | cut -d, -f1)
  DURATION=$((LEN * STEP))
  for R in $(seq 1 $REPEATS); do
    START=$((3000 + 2000 * R))   # each repeat streams different TEST images, same for every policy
    # Policy order is shuffled per trace and repeat (seeded, reproducible) so slow drift in the
    # edge machine's speed is spread across policies instead of always hitting the same ones.
    ORDER=$(python3 -c 'import random, sys; p = sys.argv[3:]; random.Random(sys.argv[1] + "-" + sys.argv[2]).shuffle(p); print(" ".join(p))' "$T" "$R" $POLICIES)
    echo "Order for ${T} r${R}: $ORDER"
    for P in $ORDER; do
      $DC exec -T edge sh netem/shape.sh 10 20 0     # neutral link during warm-up
      $DC exec -T edge python -m splitnet.netbench policy --policy "$P" --trace netem/traces/$T.csv \
        --delay-ms 10 --duration $DURATION --start $START --deadline-ms $DEADLINE --label ${T}_r$R --output $OUT
    done
  done
done
$DC exec -T edge sh netem/shape.sh off; $DC exec -T cloud sh netem/shape.sh off
echo "Done: $OUT"
