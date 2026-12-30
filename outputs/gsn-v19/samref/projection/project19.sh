#!/bin/bash
set -eo pipefail
directory="$(cd "$(dirname "$0")" && pwd)"
source "$directory/../../eval/env.sh"
"$PY" -Bu "$directory/project19.py" 0 > "$directory/projection0.log" 2>&1 &
pid0=$!
"$PY" -Bu "$directory/project19.py" 1 > "$directory/projection1.log" 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
"$PY" -Bu "$directory/project19.py" check > "$directory/check.log"
cat "$directory/check.log"
