#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  FrozenShort) total=32 ;;
  Frozen15|Frozen30) total=2 ;;
  *) exit 1 ;;
esac
phase="$1"
exec 7>"$R/tmp/worker.lock"
flock -n 7
sha256sum --quiet -c launch.sha256 color.sha256 head.sha256 score.sha256
test "$(find "models/$phase" -maxdepth 1 -name '*.json' -type f|wc -l)" -eq "$total"
echo "Starting $phase" "$(date -Is)"
if [[ "$(find "color/$phase" -maxdepth 1 -name '*.json' -type f 2>/dev/null|wc -l || :)" != "$total" ]]; then
 "$PY" -Bu color23.py "$phase" --limit 2970
fi
test "$(find "color/$phase" -maxdepth 1 -name '*.json' -type f|wc -l)" -eq "$total"
"$PY" -Bu head23.py "$phase" --limit 2970
"$PY" -Bu seal23.py "$phase"
echo "Sealed $phase" "$(date -Is)"

