#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PORT13=18813 PORT14=18814 REVS=13,14 LINKS=0 TRIALS=3 SUFFIX=release
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock14.sha256)"
node code/perf14.cjs >logs/perf14.log 2>&1
python3 code/performance14.py release >logs/perf14_summary.log
