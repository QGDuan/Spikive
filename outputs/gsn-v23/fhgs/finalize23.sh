#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
sha256sum --quiet --check launch.sha256 color.sha256 head.sha256 score.sha256
test "$(find replay -type f -name '*.json'|wc -l)" -eq 36
test "$(find measure -type f -name '*.json'|wc -l)" -eq 36
"$PY" -Bu ledger23.py --all
"$PY" -Bu calibration_check.py
"$PY" -Bu evidence23.py
"$PY" -Bu structure23.py >logs/geometry-all.log
"$PY" -Bu tables23.py >logs/tables.log
"$PY" -Bu effects23.py
"$PY" -Bu display_context23.py
"$PY" -Bu plots23.py
"$PY" -Bu audit23.py --save
"$PY" -Bu audit23.py >logs/independent-audit.log
echo "VALIDATED" "$(date -Is)"

