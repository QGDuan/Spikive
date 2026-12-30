#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
while true; do
 done_sc=0
 for sc in scan24 scan97 bonsai horse truck garden room lounge; do
  for arm in raw input; do
   if [[ -s experiment/bridge/${sc}_${arm}.csv ]]; then done_sc=$((done_sc+1)); continue; fi
   if [[ -s input/${sc}_${arm}.csv ]]; then
    "$py" -u code/bridge6.py "$sc" "$arm"
    done_sc=$((done_sc+1))
   fi
  done
 done
 if [[ "$done_sc" == 16 ]];then break;fi
 sleep 20
done
"$py" code/bridge6.py report
