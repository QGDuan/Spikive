#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/g10.sh"
export kind=$1
printf '%s\n' horse garden room scan97 truck lounge bonsai scan24 | xargs -P2 -n1 bash -c '"$py" -Bu code/g10.py "$kind" "$1" dinov3 radio >"logs/g10_probe_${kind}_$1.log" 2>&1' run
printf '%s\n' dinov3 radio | xargs -P2 -n1 bash -c '"$py" -Bu code/g10_fit.py "$kind" "$1" >"logs/g10_fit_${kind}_$1.log" 2>&1 && "$py" -Bu code/g10_rel.py "$kind" "$1" >"logs/g10_rel_${kind}_$1.log" 2>&1' run
