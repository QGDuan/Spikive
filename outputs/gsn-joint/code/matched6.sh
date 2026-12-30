#!/bin/bash
set -eu
source "$(dirname "$0")/env6.sh"
cd "$d"
while true;do
 total=0
 for sc in horse scan97 scan24 bonsai truck garden room lounge; do
  for arm in preserved reset;do
   case $arm in
    preserved) file="steady/paired/${sc}_steady.csv";;
    reset) file="steady/paired/${sc}_reset.csv";;
   esac
   if [[ -s "$file" ]];then
    if [[ ! -s "experiment/forks/${sc}_${arm}.csv" ]];then
     "$py" -u code/matched6.py "$sc" "$arm"
    fi
    total=$((total+1))
   fi
  done
 done
 if [[ "$total" == 16 ]];then break;fi
 sleep 15
done
"$py" code/matched6.py report
