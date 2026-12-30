#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/p11.sh"
"$py" -B code/p11ctrl.py
export P11_DECODER="$P11_TMP/controls.js"
sourceTags=(U0twiceFlat U0twiceSame U0twiceShuffle U0twiceNarrow U0twiceLocal twice F5twice F8twice U0fixed)
webTags=(W11twiceFlat W11twiceSame W11twiceShuffle W11twiceNarrow W11twiceLocal)
scenes=(scan97 scan24 room garden horse truck lounge bonsai)
printf '%s\n' "${scenes[@]}" | xargs -P5 -I@ node code/p11bench.cjs @ "${sourceTags[@]}" > "$P11_TMP/control.log"
"$py" -Bu code/p11eval.py "${sourceTags[@]}" > "$P11_TMP/controlscore.log" &
child=$!
export P11_SITE=1
printf '%s\n' "${scenes[@]}" | xargs -P5 -I@ node code/p11bench.cjs @ "${webTags[@]}" > "$P11_TMP/controlweb.log"
wait "$child"
"$py" -Bu code/p11eval.py "${webTags[@]}" > "$P11_TMP/controlwebscore.log"
