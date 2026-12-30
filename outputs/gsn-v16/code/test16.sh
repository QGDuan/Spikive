#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
name=$1
shift
args=()
for x in "$@";do args+=("${x%%=*}");done
"$PY" -Bu code/run16.py U14 "$@" --workers "${JOBS:-5}" >"logs/$name.log" 2>&1
(
source eval/env.sh
"$PY" devscore.py U14 U14 U15 "${args[@]}" --edge -j 3 --detail --save "/dev/shm/gsn16/eval/dev/$name.csv" >"../logs/$name.score"
)
