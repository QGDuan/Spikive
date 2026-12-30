#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
for trial in "$@";do
 if [[ $trial == cold ]];then folder=bridge;arms="raw input";else folder=forks;arms="preserved reset";fi
 while true; do
  total=0
  for sc in scan97 scan24 horse truck garden bonsai room lounge; do
   for arm in $arms;do
    if [[ -s "experiment/$folder/${sc}_${arm}.csv" ]];then
     if [[ ! -s "experiment/relay_$trial/${sc}_${arm}.csv" ]];then
      "$py" -u code/relay6.py "$trial" "$sc" "$arm"
     fi
     total=$((total+1))
    fi
   done
  done
  if [[ "$total" == 16 ]];then break;fi
  sleep 15
 done
 "$py" code/relay6.py "$trial"
done
