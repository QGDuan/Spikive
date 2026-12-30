#!/usr/bin/env bash
# Regenerate the paired results directly from the on-disk ledgers and full U15 PLY.
set -eo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/analyze15.py
"$PY" -Bu code/verify15.py
"$PY" -Bu code/tables15.py
"$PY" -Bu code/fig15.py
