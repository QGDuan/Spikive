#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
trial="$1"
shift
names=()
for x in "$@";do names+=("${x%%=*}");done
"$PY" -Bu code/run18.py U16 "$@" --workers 6 >"logs/dev$trial.log" 2>&1 || { tail -14 "logs/dev$trial.log";exit 1; }
out="$Z"
source "$Z/eval/env.sh"
for p in main cross;do
   mode=()
   if [[ $p = cross ]]; then mode=(--cross);fi
   "$PY" -Bu devscore.py U16 U17 B17 "${names[@]}" --detail "${mode[@]}" > "$out/logs/dev-$trial-$p.txt" 2>&1 || { tail -18 "$out/logs/dev-$trial-$p.txt";exit 1; }
   head -$((4*(2+${#names[@]})+1)) "$out/logs/dev-$trial-$p.txt"
done
