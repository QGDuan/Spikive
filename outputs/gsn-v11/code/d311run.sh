#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/d311.sh"
"$py" -B code/d311fetch.py L
for sc in scan97 scan24 room garden horse truck lounge bonsai;do
  if [[ ! -f "$D311_RAYS/$sc.npz" ]];then
    mkdir -p "$D311_RAYS"
    P11_TMP="$(dirname "$D311_RAYS")" "$py" -B code/u11rays.py
    break
  fi
done
"$py" -B code/d311lift.py --check
"$py" -B code/d311lift.py
"$py" -B code/d311audit.py
