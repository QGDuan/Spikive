#!/usr/bin/env bash
set -u
arm=$1;shift
for sc in "$@";do
  (date -u;"$py" -u "$a/code/train_extended.py" "$sc" "$arm") > "$w/logs/$arm-$sc.log" 2>&1
  echo "$sc $arm exit $?"
  tail -c 180 "$w/logs/$arm-$sc.log"
done
