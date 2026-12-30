#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
export OMP_WAIT_POLICY=PASSIVE
for sc in horse garden;do
 for arm in U K M;do
  echo "$sc $arm started $(date -u)"
  "$py" -u "$b/code/holdout5.py" "$sc" "$arm" >"$b/logs/holdout-$arm-$sc.log" 2>&1 || { tail -c 800 "$b/logs/holdout-$arm-$sc.log"; exit 1; }
  echo "$sc $arm done $(date -u)"
 done
done
