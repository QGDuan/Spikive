#!/usr/bin/env bash
# Start only after confirmation of the new lock.
set -euo pipefail
. "$(dirname "$0")/env.sh"
sha256sum --quiet -c protocol.sha256
"$PY" -Bu check_source.py --sealed
if ! test -s trial/receipt.json; then
  "$PY" -Bu project.py trial | tee logs/trial.log
fi
"$PY" -Bu analysis.py | tee logs/analysis.log
"$PY" -Bu verify.py | tee logs/verify.log
"$PY" -Bu decompose.py | tee logs/decompose.log
"$PY" -Bu examples.py
"$PY" -Bu mechanism.py | tee logs/mechanism.log
"$PY" -Bu coverage_audit.py |tee logs/coverage.log
"$PY" -Bu tables.py |tee logs/tables.log
"$PY" -Bu overview.py
"$PY" -Bu sensitivity.py |tee logs/sensitivity.log
