#!/usr/bin/env bash
set -eo pipefail
arm="$1"
source "$(dirname "$0")/env.sh"
sha256sum --quiet --check budget/lock.sha256
opt=()
case "$arm" in
  Budget15) test -s "$R/budget/interim.json"; opt+=(--prefix);;
  Budget30) test -s "$R/budget/scan97_sam1.json";;
  *) exit 2;;
esac
"$PY" -Bu budget_archive.py "$arm" --pack >"logs/pack_$arm.log" 2>&1
"$PY" -Bu budget_archive.py "$arm" >"logs/cold_$arm.log" 2>&1
"$PY" -Bu budget_eval.py "$arm" >"logs/eval_$arm.log" 2>&1
"$PY" -Bu budget_audit.py --save "${opt[@]}" >"logs/audit_$arm.log" 2>&1
cat "logs/audit_$arm.log"
