#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock14.sha256)"
RETAIN=1 EVAL12=edge14 bash code/bench14.sh deployed12 W14 U14 >logs/release14.log 2>&1
echo "RELEASE REPLAY OK"
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai|xargs -P5 -I@ node code/isolate14.cjs @ >metrics/isolate14.jsonl &
isopid=$!
"$py" -Bu code/qa12_events.py U14 W14 >logs/events.log 2>&1
"$py" -Bu code/qa12.py --sem --pair U14 --pair W14 >logs/qafinal.log 2>&1
wait "$isopid"
test "$(wc -l <metrics/isolate14.jsonl)" -eq 32
echo "QA OK"
