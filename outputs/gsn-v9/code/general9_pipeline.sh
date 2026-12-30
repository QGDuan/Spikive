#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/general9.sh"
kind=$1; shift
tags="$*"; tags=${tags// /}
[ "$(find models/general9/$kind -name stop.json|wc -l)" = 32 ] || { echo "Incomplete decoder set for $kind" >&2; exit 1; }
export kind tags
printf '%s\n' horse garden room truck lounge bonsai scan97 scan24 | xargs -P 3 -n 1 bash -c '"$py" -Bu code/general9_infer.py "$kind" "$tags" "$1" >"logs/general9_pred_${tags}_$1.log" 2>&1' run
"$py" -Bu code/general9_eval.py "$kind" "$@" >"logs/general9_eval_${tags}.log" 2>&1
