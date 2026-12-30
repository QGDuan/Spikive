#!/usr/bin/env bash
set -euo pipefail
for sc in room truck;do
  if ! test -s "long/fixed_low/$sc/gs_model/gs_semantic_1500.ply";then
    "$py" -u "$o/code/long_train.py" "$sc" 1500 fixed_low >"low_$sc.log" 2>&1
  fi
  "$py" -u "$o/code/external_mass.py" "$sc" fixed_low >"low_contact_$sc.log" 2>&1
  "$py" -u "$o/code/long_probe.py" "$sc" 1500 fixed_low >"low_check_$sc.log" 2>&1
  tail -1 "low_check_$sc.log"
done
