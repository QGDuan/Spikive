#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
while true; do
 total=0
 for sc in scan24 scan97 bonsai horse garden truck room lounge; do
  for arm in raw input;do
   [[ -s input/${sc}_${arm}.csv ]] || continue
   for m in profile direction;do
    [[ -s "$s/cold_light/$arm/runs/$m/$sc/verify.json" ]] || "$py" -u code/render6_train.py "$sc" "$m" --cold "$arm"
   done
   total=$((total+1))
  done
 done
 if [[ "$total" == 16 ]];then break;fi
 sleep 16
done
"$py" code/light6.py
