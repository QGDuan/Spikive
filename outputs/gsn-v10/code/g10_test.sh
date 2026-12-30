#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/g10.sh"
export kind=$1;shift
# Keep the alternative denominator paired with Q when evaluating both offline heads.
if [ "$kind" = locrep ] && [ "$*" = "Q PQ" ]; then set -- Q PQ T; fi
export tags="$*";export group="${GSN10_BATCH:-$kind}"
printf '%s\n' horse garden room scan97 truck lounge bonsai scan24 | xargs -P3 -n1 bash -c '"$py" -Bu code/g10_predict.py "$kind" "$1" $tags >"logs/g10_decode_${group}_$1.log" 2>&1' run
"$py" -Bu code/g10_eval.py "${GSN10_SOURCE:-fixed}" "$@" >"logs/g10_eval_${group}.log" 2>&1
