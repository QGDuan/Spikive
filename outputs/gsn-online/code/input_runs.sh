#!/usr/bin/env bash
# Additional focused experiments. Keep high-memory jobs bounded.
set -eu
source "$(dirname "$0")/env5.sh"
for arm in key input; do
 for sc in horse garden; do
  ARM="$arm" bash "$b/code/train5.sh" "$sc"
  for task in contacts graph eval;do
   echo "$sc $arm $task $(date -u)"
   "$py" -u "$b/code/stage5.py" "$task" "$arm" "$sc" >"$b/logs/$task-$arm-$sc.log" 2>&1
  done
 done
done
