#!/bin/bash
set -euo pipefail
set +u
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/run16.py U16 Q16=base P16=groupold M16=groupmean U16=groupspread --split blind --workers 3 >logs/unseen.log 2>&1
"$PY" -Bu code/run16.py U15 T16=groupspread --split blind --workers 3 >logs/stress.log 2>&1
