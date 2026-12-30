#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
label="$1";shift
tags=()
for name in "$@";do tags+=("${name%%=*}");done
"$PY" -Bu code/run.py "$@" --workers 7 > "logs/run-$label.log" 2>&1 || { tail -17 "logs/run-$label.log"; exit 1; }
n="$N"
source "$N/eval/env.sh"
for stat in main cross; do
   args=()
   if [[ $stat == cross ]]; then args=(--cross); fi
   "$PY" -Bu devscore.py U16 U17 U18 "${tags[@]}" --detail "${args[@]}" > "$n/logs/dev-$label-$stat.txt" 2>&1 || { tail -16 "$n/logs/dev-$label-$stat.txt";exit 1; }
   head -$((1+4*(2+$#))) "$n/logs/dev-$label-$stat.txt"
done
