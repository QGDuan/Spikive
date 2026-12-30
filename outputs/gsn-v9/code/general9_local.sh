#!/bin/bash
set -eu
source "$(dirname "$0")/general9.sh"
[[ $(find "$S/features" -name '*.npy'|wc -l) == 32 ]] || { echo "Missing scene-local fields" >&2; exit 1; }
printf '%s\n' scan97 scan24 garden horse room truck lounge bonsai | xargs -P3 -n1 bash -c '"$py" -Bu code/general9_local.py "$1" >"logs/general9_probe_$1.log" 2>&1' run
printf '%s\n' sam1 sam2 dinov3 radio | xargs -P4 -n1 bash -c '"$py" -Bu code/general9_fit.py local "$1" >"logs/general9_fit_local_$1.log" 2>&1' run
tail -4 logs/general9_fit_local_sam2.log
