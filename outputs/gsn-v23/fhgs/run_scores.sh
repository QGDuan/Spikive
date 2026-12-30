#!/bin/bash
# Queue a sealed cohort. Never train on or re-tune to scoring pixels.
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  FrozenShort|Frozen15|Frozen30) ;;
  *) exit 1 ;;
esac
exec 7>"$R/tmp/worker.lock"
flock -n 7
test -f "locks/$1.json"
echo "Start scoring $1" "$(date -Is)"
"$PY" -Bu measure23.py "$1" --limit 2850
"$PY" -Bu tables23.py "$1"
echo "Finish scoring $1" "$(date -Is)"

