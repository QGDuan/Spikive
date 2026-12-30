#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b"
export OMP_WAIT_POLICY=PASSIVE
for pair in "$@";do
 sc=${pair%-*}
 arm=${pair#*-}
 if [ -f "metrics/paper5_${arm}_${sc}.csv" ];then continue;fi
 echo "$pair $(date -u)"
 "$py" -u code/paper5.py "$sc" "$arm" > "logs/paper5-$arm-$sc.log" 2>&1 || { tail -c 460 "logs/paper5-$arm-$sc.log";exit 1; }
done
