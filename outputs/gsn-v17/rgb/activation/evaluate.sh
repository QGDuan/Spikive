#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/../env.sh"
sha256sum -c activation/eval.sha256
test -s activation/trust_lock.json
"$PY" -Bu activation/outer17.py 0 >activation/logs/outer0.log 2>&1 & p0=$!
"$PY" -Bu activation/outer17.py 1 >activation/logs/outer1.log 2>&1 & p1=$!
wait "$p0"
wait "$p1"
"$PY" -Bu activation/results17.py >activation/logs/summary.log 2>&1
