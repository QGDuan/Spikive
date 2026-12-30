#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
first="$1"
"$PY" -u dev.py "$@" -j4 |tee "$B17/$first-dev.log"
cd ../eval; source env.sh
"$PY" devscore.py U16 U16 "$@" --detail --save "$B17/$first-scores.csv" |tee "$B17/$first-scores"
