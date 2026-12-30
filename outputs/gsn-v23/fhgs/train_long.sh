#!/bin/bash
set -euo pipefail
set +u
source "$(dirname "$0")/env.sh"
[[ "$1" = scan97 || "$1" = horse ]]
exec 8>"$R/tmp/$1.lock";flock -n 8
echo "Resume guard $1 $$" "$(date -Is)" >>logs/$1.log
exec "$PY" -Bu train23.py --long --scene "$1" --teacher sam1 --limit 1640 >>logs/$1.log 2>&1
