#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/general9.sh"
export kind=$1
printf '%s\n' scan97 scan24 garden horse room truck lounge bonsai | xargs -P3 -n1 bash -c '"$py" -Bu code/general9_rel.py "$1" "$kind" >"logs/general9_amb_${kind}_$1.log" 2>&1' run
printf '%s\n' sam1 sam2 dinov3 radio | xargs -P4 -n1 bash -c '"$py" -Bu code/general9_rel.py "$kind" "$1" >"logs/general9_rel_${kind}_$1.log" 2>&1' run
