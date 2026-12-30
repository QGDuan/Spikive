#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  Bound15|Bound30) phase="$1";;
  *) exit 2;;
esac
f="$R/fields/$phase/scan97/sam1.json"
if [[ ! -s "$f" ]]; then echo "Missing sealed endpoint $f";exit 1;fi
"$PY" -Bu archive22.py "$phase" --pack
"$PY" -Bu archive22.py "$phase" --cold
"$PY" -Bu measure22.py "$phase"
"$PY" -Bu structure22.py "$phase"
if [[ "$phase" = Bound30 ]];then
   "$PY" -Bu decompose22.py
fi
