#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
cp code/p11pure.js code/u11core.js
sed -E 's/\b32\b/256/g' code/u11core.js > code/u11wide.js
export U11_MODE="${U11_MODE:-twice}"
fields="${*:-E1 U1 EB J1 U0 L0 E0}"
for s in scan97 horse garden room lounge truck bonsai scan24; do
  node code/u11bench.cjs "$s" $fields
done
tags=()
for f in $fields; do
 for mode in ${U11_MODE//,/ };do tags+=("${f}_${mode}");done
done
"$py" -Bu code/u11eval.py "${tags[@]}"
