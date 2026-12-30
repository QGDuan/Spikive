#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
cp code/p11bidirect.js code/u11core.js
sed -E 's/\b32\b/256/g' code/u11core.js > code/u11wide.js
export U11_MODE=bi
fields="U0 E0 E1 EB L0 U1 J1 JA UA UP R1 R2 R3"
export fields
printf '%s\n' scan97 horse garden room lounge truck bonsai scan24 | xargs -n1 -P3 bash -c 'node code/u11bench.cjs "$1" $fields' _
tags=()
for f in $fields;do tags+=("${f}_bi"); done
"$py" -Bu code/u11eval.py "${tags[@]}"
