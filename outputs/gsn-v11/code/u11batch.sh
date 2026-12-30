#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
cp code/p11pure.js code/u11core.js
sed -E 's/\b32\b/256/g' code/u11core.js > code/u11wide.js
sed -e "s/T=('sam1','sam2','dinov3','radio')/T=('sam1',)/" -e 's/^    assert len(raw)==(761 if.*/    assert len(raw)==761/' -e 's/p11_/u11_/g' code/p11eval.py >code/u11eval.py
fields="E1 U1 EB J1 U0 L0 E0"
for s in scan97 horse garden room lounge truck bonsai scan24; do
  while [[ ! -f metrics/u11_sources_${s}.csv ]];do sleep 1; done
  node code/u11bench.cjs "$s" $fields
done
tags=()
for f in $fields; do tags+=("${f}_fixed" "${f}_adaptive");done
"$py" -Bu code/u11eval.py "${tags[@]}"
