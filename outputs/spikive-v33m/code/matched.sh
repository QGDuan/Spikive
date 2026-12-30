#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${PY:?Set PY to the gaussian_neurons python interpreter}"
"$PY" -Bu code/paired_infer.py seal
pids=()
for slice in 0 1 2; do
   "$PY" -Bu code/paired_infer.py "$slice" 3 >"logs/matched-$slice.log" 2>&1 &
   pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
tail -n 3 logs/matched-*.log
exit "$status"
