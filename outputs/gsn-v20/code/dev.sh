#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
test "$(ls "$D"/eval/dev/in/*U16.json|wc -l)" = 32
label="$1";shift
tags=()
for name in "$@";do tags+=("${name%%=*}");done
"$PY" -Bu code/infer.py "$@" --jobs 7 > "logs/run-$label.log" 2>&1 || { tail -19 "logs/run-$label.log"; exit 1; }
source "$N/eval/env.sh"
for stat in main cross; do
   args=()
   if [[ $stat == cross ]]; then args=(--cross); fi
   "$PY" -Bu devscore.py U16 U18 "${tags[@]}" --detail "${args[@]}" > "$V20/logs/dev-$label-$stat.txt" 2>&1 || { tail -18 "$V20/logs/dev-$label-$stat.txt";exit 1; }
   head -$((1+4*(1+$#))) "$V20/logs/dev-$label-$stat.txt"
done
