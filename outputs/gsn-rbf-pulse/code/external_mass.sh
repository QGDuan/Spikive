#!/usr/bin/env bash
set -euo pipefail
for sc in "$@";do
  if ! test -s "long/fixed_mass/$sc/gs_model/gs_semantic_1500.ply";then
    "$py" -u "$o/code/long_train.py" "$sc" 1500 fixed_mass >"mass_$sc.log" 2>&1
  fi
  for kind in fixed fixed_mass; do
    "$py" -u "$o/code/external_mass.py" "$sc" "$kind" > "mass_contact_${kind}_$sc.log" 2>&1
    "$py" -u "$o/code/long_probe.py" "$sc" 1500 "$kind" >"mass_check_${kind}_$sc.log" 2>&1
    tail -1 "mass_check_${kind}_$sc.log"
  done
done
