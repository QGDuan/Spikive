#!/bin/bash
set -u
source "$(dirname "$0")/env6.sh"
cd "$d"
for k in "$@"; do
 sc=${k%-*}; arm=${k#*-}
 [ -s input/${sc}_${arm}.csv ] && continue
 echo "$k start $(date -u)"
 "$py" -u code/input6.py "$sc" "$arm" >"logs/in-$k.log" 2>&1 || tail -6 "logs/in-$k.log"
 echo "$k end $(date -u)"
done
