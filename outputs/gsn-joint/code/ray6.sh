#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
mkdir -p logs/rays
for sc in scan97 truck bonsai horse scan24 room garden lounge; do
 for arm in input reset raw preserved;do
  if [[ -f "experiment/ray_cold/${sc}_$arm.csv" || -f "experiment/ray_paired/${sc}_$arm.csv" ]];then continue;fi
  echo "$sc $arm"
 done
done | xargs -n2 -P3 bash -c '"$py" -u code/ray6.py "$1" "$2" >"logs/rays/${1}_$2.log" 2>&1' _
"$py" code/ray6.py report
