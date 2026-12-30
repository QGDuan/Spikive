#!/usr/bin/env bash
set -eu
while ! test -f "$w/anchored/scan24/success.json"; do sleep 5 ; done
for job in contacts graph time eval;do
  echo "begin $job";date -u
  "$py" -u "$a/code/stage.py" "$job" anchored scan24 > "$w/logs/$job-anchored-scan24.log" 2>&1
  echo "ok $job"
done
"$py" -u "$a/code/add_condition.py" scan24 anchored consensus
