#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
 BoundShort|Bound15|Bound30) arm="$1";;
 *)exit 2;;
esac
[[ -s "$R/horse/fields/$arm/horse/sam1.json" ]]
"$PY" -Bu horse22.py pack "$arm"
"$PY" -Bu horse22.py cold "$arm"
if [[ "$arm" = BoundShort ]];then
   "$PY" -Bu horse22.py measure D19
fi
"$PY" -Bu horse22.py measure "$arm"
if [[ "$arm" = Bound30 ]];then
   "$PY" -Bu horse22.py decompose Bound30
   "$PY" -Bu horse22.py examples Bound30
fi
