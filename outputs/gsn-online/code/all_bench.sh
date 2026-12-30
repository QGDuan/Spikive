#!/usr/bin/env bash
# Run sequentially to avoid one CPU benchmark contending with another.
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b";export OMP_WAIT_POLICY=PASSIVE
if [[ ${1:-} == --queue ]];then
 for sc in horse garden room scan97 truck lounge bonsai scan24;do
  until [[ -s "metrics/perf_v5_${sc}.csv" && -s "checkpoints/v5/${sc}.zip" ]];do sleep 8;done
 done
fi
echo "bench starting $(date -u)"
"$py" -u -c "from perf5 import *;os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[7]});[measure('v5',sc) for sc in SCENES]" > logs/latency_all.log 2>&1
echo "latency verified $(date -u)"
"$py" -u code/batch5_bench.py v5 all >logs/batch_all.log 2>&1
echo "batch verified $(date -u)"
"$py" -u code/scalebatch_bench.py all --archive >logs/scale_all.log 2>&1
echo "scale verified $(date -u)"
"$py" -u code/episode_bench.py all >logs/episode_all.log 2>&1
echo "probes verified $(date -u)"
