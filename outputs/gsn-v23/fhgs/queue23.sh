#!/bin/bash
# Phase-serial replay after 32 short color heads and two long training processes have started.
set -eo pipefail
source "$(dirname "$0")/env.sh"
wait_file() {
  for _ in {1..900}; do
    [[ -f "$1" ]] && return
    sleep 3
  done
  echo "Missing $1" >&2
  exit 1
}
finish_and_replay() {
  wait_file "models/$1/scan97_sam1.json"
  wait_file "models/$1/horse_sam1.json"
  echo "Collect $1" "$(date -Is)"
  bash finish_phase.sh "$1" >>"logs/phase-$1.log" 2>&1
  "$PY" -Bu export23.py "$1" --record >>"logs/cold-$1.log" 2>&1 &
  replay=$!
  bash run_scores.sh "$1" >>"logs/score-$1.log" 2>&1
  wait "$replay"
  echo "Done $1" "$(date -Is)"
}
case "$1" in
  start)
    wait_file locks/FrozenShort.json
    sleep 2
    finish_and_replay Frozen15
    bash run_scores.sh FrozenShort >>logs/score-FrozenShort.log 2>&1
    echo "Done FrozenShort" "$(date -Is)"
    finish_and_replay Frozen30 ;;
  FrozenShort) bash run_scores.sh "$1" >>"logs/score-$1.log" 2>&1 ;;
  Frozen15|Frozen30) finish_and_replay "$1" ;;
  *) exit 1 ;;
esac

