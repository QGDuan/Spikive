#!/bin/bash
set -eo pipefail
directory="$(cd "$(dirname "$0")" && pwd)"
source "$directory/../../eval/env.sh"
"$PY" -Bu "$directory/alternate19.py" 0 > "$directory/alternate0.log" 2>&1 &
pid0=$!
"$PY" -Bu "$directory/alternate19.py" 1 > "$directory/alternate1.log" 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
"$PY" -Bu "$directory/alternate19.py" check > "$directory/alternate_check.log"
cat "$directory/alternate_check.log"
