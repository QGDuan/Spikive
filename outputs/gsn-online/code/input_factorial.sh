#!/usr/bin/env bash
# Additional 2x2 input ablation. train5.sh skips finished models.
set -euo pipefail
source "$(dirname "$0")/env5.sh"
for arm in geo mass;do
 for sc in horse garden;do
  echo "begin $arm $sc $(date -u)"
  ARM="$arm" bash "$b/code/train5.sh" "$sc"
  for task in contacts graph eval;do
   echo "begin $task $arm $sc $(date -u)"
   "$py" -u "$b/code/stage5.py" "$task" "$arm" "$sc" >"$b/logs/$task-$arm-$sc.log" 2>&1
  done
  "$py" -u "$b/code/scale_replay.py" "$arm/$sc" >"$b/logs/relative-$arm-$sc.log" 2>&1
  echo "done $arm $sc $(date -u)"
 done
done
