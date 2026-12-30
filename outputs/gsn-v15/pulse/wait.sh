#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
while true; do
  if grep -lE 'Traceback|AssertionError|out of memory|Killed' logs/{transfers,x15,watch,extra_checked,pair,counts_checked}.log;then exit 1;fi
  n=$(find checks -name '*_U15_paths.csv.gz'|wc -l)
  h=$(find ../history/views -name '*_U15*.csv.gz'|wc -l)
  w=$(find checks -name '*_U15gt.json'|wc -l)
  printf '%s   memberships=%s/32   crossed=%s/32   native projections=%s/96\n' "$(date +%T)" "$n" "$w" "$h"
  if [[ $n == 32 && $h == 96 && $w == 32 ]];then break;fi
  sleep 30
done
bash verify.sh >logs/verified.log 2>&1 || { tail -20 logs/verified.log;exit 1; }
tail -3 logs/verified.log
