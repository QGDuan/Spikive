#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
for m in "$@";do
 (until [[ -s models/$m/selector.json ]];do sleep 5;done
 "$py" -u code/anchor8.py $m >logs/anchor_$m.log 2>&1) &
done;wait
