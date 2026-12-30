#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/g10.sh"
printf '%s\n' horse garden room scan97 truck lounge bonsai scan24 | xargs -P3 -n1 bash -c '"$py" -Bu code/g10_shape.py native "$1" >"logs/g10_shape_$1.log" 2>&1' run
"$py" -Bu code/g10_eval.py fixed H S >logs/g10_eval_shape.log 2>&1
