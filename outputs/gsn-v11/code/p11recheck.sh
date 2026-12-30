#!/bin/bash
# Standalone playback of deployed pulse source without regenerating archived measurements.
set -eo pipefail
source "$(dirname "$0")/p11.sh"
"$py" -B code/p11prep.py
export P11_PREVIEW="$P11_TMP/pure17"
"$py" -B code/p11cache.py
export P11_SITE=1 P11_DECODER=$P11/code/p11bidirect.js P11_FINAL=1
unset P11_REPLAY P11_TEACHERS
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P3 -I@ node code/p11bench.cjs @ U0symmetric W11symmetric
"$py" -B code/p11verify.py
