#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/p11.sh"
"$py" -B code/p11finalctrl.py
export P11_DECODER="$P11_TMP/finalcontrols.js" P11_SITE=1
sourceTags=(U0symmetricFlat U0symmetricSame U0symmetricShuffle U0symmetricNarrow symmetric F5symmetric F8symmetric)
webTags=(W11symmetricFlat W11symmetricSame W11symmetricShuffle W11symmetricNarrow)
scenes=(scan97 scan24 room garden horse truck lounge bonsai)
printf '%s\n' "${scenes[@]}" | xargs -P5 -I@ node code/p11bench.cjs @ "${webTags[@]}" > "$P11_TMP/finalweb.log"
"$py" -Bu code/p11eval.py "${webTags[@]}" > "$P11_TMP/finalwebscore.log" &
child=$!
printf '%s\n' "${scenes[@]}" | xargs -P5 -I@ node code/p11bench.cjs @ "${sourceTags[@]}" > "$P11_TMP/finalcontrol.log"
wait "$child"
"$py" -Bu code/p11eval.py "${sourceTags[@]}" > "$P11_TMP/finalcontrolscore.log"
