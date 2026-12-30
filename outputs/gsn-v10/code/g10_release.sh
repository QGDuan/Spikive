#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/g10.sh"
printf '%s\n' scan97 horse garden room truck lounge bonsai scan24 |
 xargs -P3 -n1 bash -c '"$py" -Bu code/g10_release.py "$1" >"logs/g10_release_$1.log" 2>&1' run
"$py" -Bu code/g10_eval.py safe Z >logs/g10_eval_Z.log 2>&1
