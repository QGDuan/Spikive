#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env7.sh"
cd "$r"
for name in "$@";do
 while [[ $(find "$v/grids/$name" -name '*.npz' 2>/dev/null|wc -l) -ne 138 ]]; do sleep 8;done
 "$py" -u code/grid7.py "$name" >"logs/quality_$name.log" 2>&1 &
 eval_pid=$!
 wait "$eval_pid"
 bash code/run7.sh "$name" "$name" >"logs/gsn_$name.log" 2>&1
done
